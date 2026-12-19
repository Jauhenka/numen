"""Read-only visual projection. No audio, inputs, participant IDs or delivery authority."""

import asyncio
from contextlib import asynccontextmanager
from secrets import token_urlsafe
from typing import Literal

from pydantic import Field

from .contracts import (
    ActionEnvelope,
    DeliveryAck,
    Expression,
    ExpressionSet,
    Identifier,
    LookAt,
    Record,
    SchemaVersion,
    SpeechSegment,
)


class Hello(Record):
    schema_version: SchemaVersion
    type: Literal["hello"]
    token: str = Field(repr=False, max_length=128)


class Frame(Record):
    schema_version: SchemaVersion = 1
    type: Literal["snapshot", "state", "speech.cancel"] = "snapshot"
    run_id: Identifier
    character_id: Identifier
    turn_id: Identifier | None = None
    segment_id: Identifier | None = None
    sequence: int = Field(default=0, ge=0)
    epoch: int = Field(default=0, ge=0)
    at_s: float = Field(ge=0)
    status: Literal["idle", "thinking", "listening", "speaking", "paused"] = "idle"
    expression: Expression = "idle"
    intensity: float = Field(default=0.5, ge=0, le=1)
    gaze: LookAt = LookAt(x=0, y=0, active=False)
    mouth: float = Field(default=0, ge=0, le=1)
    sample_at_s: float | None = Field(default=None, ge=0)
    caption: str = Field(default="", max_length=1024)


class Presentation:
    """Coalesce for slow screens. A late subscriber sees only new speech."""

    def __init__(self, runtime):
        if (
            not runtime._scene.audience.unknown_present
            or runtime.output.free != runtime.output.capacity
        ):
            raise ValueError("attach the screen before starting a public session")
        self.clock = runtime.clock
        self.token = token_urlsafe(32)
        state = runtime.state
        self.frame = Frame(
            run_id=state.run_id, character_id=state.character_id, at_s=self.clock()
        )
        self.pending: dict[str, ActionEnvelope] = {}
        self.clients: dict[asyncio.Queue, int] = {}
        self.speech_seq = 0
        self.lines: list[tuple[int, str]] = []
        self._human_gaze = self.frame.gaze
        self._object_gaze = None
        self.update_state(state)
        runtime.output.presentation = self

    def focus_object(self, gaze: LookAt | None):
        if self._object_gaze != gaze:
            self._object_gaze = gaze
            self._publish(gaze=self._human_gaze)

    def _publish(self, kind="state", **updates):
        if "gaze" in updates:
            self._human_gaze = updates["gaze"]
            updates["gaze"] = self._object_gaze or self._human_gaze
        old = self.frame
        now = self.clock()
        if updates.get("status", old.status) != "speaking":
            updates["sample_at_s"] = None
        elif (
            "sample_at_s" not in updates
            and old.sample_at_s is not None
            and now - old.sample_at_s >= 0.23
        ):
            updates["mouth"] = 0
        self.frame = Frame(
            **(
                old.model_dump()
                | {"type": kind, "sequence": old.sequence + 1, "at_s": now}
                | updates
            )
        )
        for queue, joined in self.clients.items():
            if queue.full():
                queue.get_nowait()
            frame = self.frame
            if frame.segment_id and joined >= self.speech_seq:
                frame = self._silent(frame)
            elif self.lines and joined >= self.lines[0][0]:
                frame = frame.model_copy(
                    update={
                        "caption": " ".join(line for seq, line in self.lines if seq > joined)
                    }
                )
            queue.put_nowait(frame)

    @staticmethod
    def _silent(frame):
        return frame.model_copy(
            update={
                "mouth": 0.0,
                "sample_at_s": None,
                "caption": "",
                "segment_id": None,
                "status": "idle" if frame.status == "speaking" else frame.status,
            }
        )

    @asynccontextmanager
    async def subscribe(self):
        queue = asyncio.Queue(maxsize=1)
        self.clients[queue] = self.frame.sequence
        queue.put_nowait(self._silent(self.frame).model_copy(update={"type": "snapshot"}))
        try:
            yield queue
        finally:
            self.clients.pop(queue, None)

    def thinking(self, turn_id):
        if self.frame.status != "speaking":
            self.lines.clear()
            self._publish(
                turn_id=turn_id,
                segment_id=None,
                status="thinking",
                expression="thinking",
                caption="",
            )

    def update_state(self, state):
        target = state.attention
        values = {"gaze": LookAt(x=target.x, y=target.y, active=target.track_id is not None)}
        if self.frame.status != "speaking":
            values.update(
                status="paused" if state.paused else "listening" if state.speaking else "idle",
                expression=state.expression,
                intensity=state.affect.arousal,
            )
            if state.expression == "thinking":
                values["expression"] = (
                    self.frame.expression if self.frame.segment_id else "idle"
                )
        self._publish(**values)

    def observe(self, action: ActionEnvelope):
        if action.run_id != self.frame.run_id:
            return
        payload = action.payload
        if isinstance(payload, SpeechSegment):
            self.pending[action.action_id] = action
        elif isinstance(payload, LookAt):
            self._publish(gaze=payload)
        elif (
            isinstance(payload, ExpressionSet)
            and self.frame.status != "speaking"
            and payload.expression != "thinking"
        ):
            self._publish(expression=payload.expression, intensity=payload.intensity)

    def _speech(self, action, **updates):
        payload = action.payload
        expression = payload.emotion if payload.emotion != "neutral" else "idle"
        self.speech_seq = self.frame.sequence + 1
        # Adjacent terminal phrases can arrive within one frame. Keep a short
        # rolling caption and exclude anything delivered before subscription.
        if action.turn_id != self.frame.turn_id or updates["status"] == "speaking":
            self.lines.clear()
        self.lines.append((self.speech_seq, payload.text))
        while sum(len(line) + 1 for _, line in self.lines) > 241 and len(self.lines) > 1:
            self.lines.pop(0)
        self._publish(
            turn_id=action.turn_id,
            segment_id=action.action_id,
            caption=" ".join(line for _, line in self.lines),
            expression=expression,
            **updates,
        )

    def level(self, turn_id, segment_id, openness):
        action = self.pending.get(segment_id)
        if not action or action.turn_id != turn_id:
            return
        now = self.clock()
        if self.frame.segment_id != segment_id:
            self._speech(action, mouth=openness, status="speaking", sample_at_s=now)
        elif self.frame.sample_at_s is None or now - self.frame.sample_at_s >= 1 / 30:
            self._publish(mouth=openness, sample_at_s=now)

    def receipt(self, ack: DeliveryAck):
        if ack.status == "segment.started":
            return
        action = self.pending.pop(ack.action_id, None)
        if not action:
            return
        if ack.status == "segment.cancelled":
            self.cancel(ack.turn_id)
        elif self.frame.segment_id == ack.action_id:
            self._publish(mouth=0, status="idle")
        else:
            # Text is visible only when the terminal confirms delivery.
            self._speech(action, mouth=0, status="idle")

    def cancel(self, turn_id=None):
        for key, action in list(self.pending.items()):
            if turn_id is None or action.turn_id == turn_id:
                del self.pending[key]
        if turn_id is None or turn_id == self.frame.turn_id:
            self.lines.clear()
            self._publish(
                "speech.cancel",
                epoch=self.frame.epoch + 1,
                mouth=0,
                status="idle",
                caption="",
                segment_id=None,
                expression="idle",
            )
