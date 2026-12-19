"""Validated speech and the presentation boundary. No model commands or device I/O."""

import asyncio
import re
import unicodedata
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from uuid import uuid4

from .contracts import ActionEnvelope, DeliveryAck, SpeechCancel, SpeechSegment
from .presentation import Presentation
from .providers.llm import LLMChunk, LLMProvider, LLMRequest
from .telemetry import TurnTimings


class SpeechParser:
    """One bounded reply. Keep markup state across transport boundaries."""

    def __init__(self, voice_id: str):
        self.voice_id = voice_id
        self._emotion = "neutral"
        self._text = ""
        self._tag = ""
        self._hidden = []
        self._directive = ""
        self._size = 0

    def _cue(self, name: str) -> None:
        self._emotion = (
            name if name in {"joy", "sadness", "curiosity", "surprise"} else "neutral"
        )

    def _markup(self, tag: str) -> None:
        tag = tag.strip().lower()
        if self._hidden:
            if tag == "/" + self._hidden[-1]:
                self._hidden.pop()
            elif tag in {"think", "reasoning", "tool", "tool_call"}:
                self._hidden.append(tag)
        elif tag in {"think", "reasoning", "tool", "tool_call"}:
            self._hidden.append(tag)
        elif match := re.fullmatch(r'emotion="([a-z]+)"', tag):
            self._cue(match[1])
        elif tag.startswith("emotion") or tag == "/emotion":
            self._cue("neutral")
        else:
            raise ValueError("unsupported markup")

    def _flush(self, segments: list[SpeechSegment], cut: int = 240) -> None:
        text, self._text = self._text[:cut].strip(), self._text[cut:]
        if text:
            segments.append(
                SpeechSegment(voice_id=self.voice_id, text=text, emotion=self._emotion)
            )

    def feed(self, chunk: LLMChunk) -> list[SpeechSegment]:
        self._size += len(chunk.text or chunk.directive)
        if self._size > 1024:
            raise ValueError("reply too long")
        if chunk.directive:
            self._directive += chunk.directive
            if len(self._directive) > 128:
                raise ValueError("directive too long")
            return []
        if self._directive:
            self._cue(self._directive)
            self._directive = ""
        segments = []
        for char in chunk.text:
            if self._tag:
                if char == ">":
                    self._markup(self._tag[1:])
                    self._tag = ""
                elif len(self._tag) > 128:
                    raise ValueError("markup too long")
                else:
                    self._tag += char
            elif char == "<":
                self._tag = "<"
            elif not self._hidden:
                if char in "\r\n" and not self._text.strip():
                    continue  # Paragraph spacing between segments is never spoken.
                if char in ">{}[]`" or unicodedata.category(char).startswith("C"):
                    raise ValueError("unsafe speech")
                self._text += char
                if char in ".!?…。！？":
                    self._flush(segments)
                elif len(self._text) >= 240:
                    cut = self._text.rfind(" ")
                    self._flush(segments, cut + 1 if cut > 0 else 240)
        return segments

    def finish(self) -> list[SpeechSegment]:
        if self._tag or self._hidden:
            raise ValueError("incomplete markup")
        segments = []
        self._flush(segments)
        return segments


@dataclass
class _Pending:
    turn_id: str
    run_id: str
    character_id: str
    length: int
    confirmed: int | None = None
    revoked: asyncio.Event = field(default_factory=asyncio.Event)


class OutputCoordinator:
    """Single-loop queue. Cancellation has a separate priority lane."""

    def __init__(self, capacity: int = 64, record: Callable[[DeliveryAck], None] | None = None):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.presentation: Presentation | None = None
        self.capacity = capacity
        self.ready = asyncio.Event()
        self._record = record
        self._receipts: deque[DeliveryAck] = deque(maxlen=capacity)
        self._queue: deque[ActionEnvelope] = deque()
        self._stops: deque[ActionEnvelope] = deque()
        self._pending: dict[str, _Pending] = {}
        self._sequence: dict[str, int] = {}
        self._producer: tuple[str, str] | None = None

    def begin(self, run_id: str) -> str:
        """Only the serialized producer may open a new, never reused turn."""
        if self._producer is not None:
            raise RuntimeError("another turn is producing output")
        turn = str(uuid4())
        self._producer = (run_id, turn)
        self._sequence[turn] = 0
        return turn

    def finish(self, turn_id: str) -> None:
        if self._producer and self._producer[1] == turn_id:
            self._producer = None
            self._forget_if_idle(turn_id)

    @property
    def receipts(self) -> tuple[DeliveryAck, ...]:
        """Most recent terminal receipts, including uncertainty. Contains no dialogue."""
        return tuple(self._receipts)

    @property
    def speech_pending(self):
        return bool(self._pending) or any(a.type == "speech.segment" for a in self._queue)

    @property
    def free(self) -> int:
        return self.capacity - len(self._queue)

    async def submit(self, action: ActionEnvelope) -> None:
        turn = action.turn_id
        if (action.run_id, turn) != self._producer:
            return
        if action.sequence <= self._sequence[turn]:
            return
        if not self.free:
            raise BufferError("output queue full")
        self._sequence[turn] = action.sequence
        self._queue.append(action)
        self.ready.set()

    def _forget_if_idle(self, turn: str) -> None:
        if self._producer and self._producer[1] == turn:
            return
        if not any(a.turn_id == turn for a in self._queue) and not any(
            p.turn_id == turn for p in self._pending.values()
        ):
            self._sequence.pop(turn, None)

    def pop(self) -> ActionEnvelope | None:
        if self._stops:
            return self._stops.popleft()
        if not self._queue:
            self.ready.clear()
            return None
        action = self._queue[0]
        if isinstance(action.payload, SpeechSegment):
            if len(self._pending) >= self.capacity:
                raise BufferError("acknowledge outstanding speech before consuming more")
            self._pending[action.action_id] = _Pending(
                action.turn_id, action.run_id, action.character_id, len(action.payload.text)
            )
        if self.presentation:
            self.presentation.observe(action)
        self._queue.popleft()
        self._forget_if_idle(action.turn_id)
        return action

    def cancellation(self, action: ActionEnvelope) -> asyncio.Event:
        """Wake an adapter even while it is blocked synthesizing or playing."""
        item = self._pending[action.action_id]
        if item.turn_id != action.turn_id:
            raise ValueError("incorrect playback turn")
        return item.revoked

    async def cancel(self, turn_id: str) -> None:
        if turn_id not in self._sequence:
            return
        if self.presentation:
            self.presentation.cancel(turn_id)
        self.finish(turn_id)
        self._queue = deque(a for a in self._queue if a.turn_id != turn_id)
        sequence = self._sequence.pop(turn_id, 0)
        sent = False
        for item in self._pending.values():
            if item.turn_id == turn_id:
                item.revoked.set()
                if sent:
                    continue
                self._stops.append(
                    ActionEnvelope(
                        action_id=str(uuid4()),
                        turn_id=turn_id,
                        run_id=item.run_id,
                        character_id=item.character_id,
                        sequence=sequence + 1,
                        type="speech.cancel",
                        payload=SpeechCancel(),
                    )
                )
                self.ready.set()
                sent = True

    async def interrupt(self) -> None:
        for turn in list(self._sequence):
            await self.cancel(turn)
        if self.presentation and (
            self.presentation.frame.segment_id or self.presentation.frame.status == "thinking"
        ):
            self.presentation.cancel()

    async def ack(self, receipt: DeliveryAck) -> None:
        item = self._pending.get(receipt.action_id)
        if item is None or item.turn_id != receipt.turn_id:
            return  # Unknown, already terminal, or from a previous run.
        end = receipt.delivered_end
        if receipt.status == "segment.completed":
            if end is not None and end != item.length:
                raise ValueError("completion requires the full segment")
            end = item.length
        if end is None:
            end = item.confirmed
        if end is not None and not (item.confirmed or 0) <= end <= item.length:
            raise ValueError("invalid delivered range")
        receipt = receipt.model_copy(update={"delivered_end": end})
        if self._record:
            self._record(receipt)
        if self.presentation:
            self.presentation.receipt(receipt)
        if receipt.status == "segment.started":
            item.confirmed = end
        else:
            self._receipts.append(receipt)
            del self._pending[receipt.action_id]
            self._forget_if_idle(item.turn_id)


class ReplyStream:
    """Per-turn generation lifetime. Revocation does not wait for a provider."""

    def __init__(
        self,
        voice_id: str,
        publish: Callable[[SpeechSegment], Awaitable[None]],
        clock: Callable[[], float],
        tasks: set[asyncio.Task],
    ):
        self.parser = SpeechParser(voice_id)
        self.publish = publish
        self.clock = clock
        self.timings = TurnTimings()
        self.buffer: list[SpeechSegment] = []
        self.started = 0.0
        self.tasks = tasks
        self.stopped = asyncio.Event()

    async def generate(
        self, provider: LLMProvider, request: LLMRequest, buffered: bool
    ) -> bool:
        if self.stopped.is_set():
            return False
        if len(self.tasks) >= 2:
            raise RuntimeError("model provider busy")
        worker = asyncio.create_task(self._read(provider, request, buffered))
        self.tasks.add(worker)

        def retire(task):
            self.tasks.discard(task)
            if not task.cancelled():
                task.exception()  # Consume errors even if cancellation won the race.

        worker.add_done_callback(retire)
        stop = asyncio.create_task(self.stopped.wait())
        try:
            await asyncio.wait((worker, stop), return_when=asyncio.FIRST_COMPLETED)
            return not self.stopped.is_set() and worker.result()
        finally:
            stop.cancel()
            if not worker.done():
                self.stopped.set()
                worker.cancel()

    async def _read(self, provider: LLMProvider, request: LLMRequest, buffered: bool) -> bool:
        self.started = self.clock()
        held = []
        stream = provider.stream(request)
        try:
            async for chunk in stream:
                if self.stopped.is_set():
                    return False
                if self.timings.ttft_ms is None and chunk.text:
                    self.timings.ttft_ms = (self.clock() - self.started) * 1000
                try:
                    held.extend(self.parser.feed(chunk))
                except ValueError:
                    return False
                if not buffered:
                    await self._emit(held)
            if self.stopped.is_set():
                return False
            try:
                held.extend(self.parser.finish())
            except ValueError:
                return False
            if buffered:
                self.buffer = held
                return bool(held)
            await self._emit(held)
            return bool(self.timings.segment_ms)
        finally:
            if close := getattr(stream, "aclose", None):
                await close()

    def mark_segment(self) -> None:
        self.timings.segment_ms.append((self.clock() - self.started) * 1000)

    async def _emit(self, held: list[SpeechSegment]) -> None:
        for segment in held:
            if self.stopped.is_set():
                return
            await self.publish(segment)
            self.mark_segment()
        held.clear()
