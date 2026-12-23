"""Serialized cognitive turns, volatile encounter state and low-priority reflection."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, asynccontextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic
from typing import Self
from uuid import uuid4
from weakref import WeakSet, WeakValueDictionary

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import tracing_context

from .config import CharacterDefinition
from .contracts import (
    ActionEnvelope,
    Control,
    Event,
    ExpressionSet,
    LookAt,
    Outcome,
    Position,
    SpeechSegment,
    TextInput,
    TurnResult,
)
from .graph import GraphDeps, build_graph
from .identity import ArrivalMatcher, SessionFaces
from .introductions import Introductions
from .larpstack import GameIndex
from .memory import MemoryRecord, MemoryRepository, MemoryScope
from .objects import Detection, ObjectFocus
from .output import OutputCoordinator, ReplyStream
from .policy import Audience, Policy
from .providers.llm import LLMProvider
from .providers.vision import VisionProvider
from .reflection import ReflectionProposal, consolidate
from .riddles import RiddleGame
from .state import CharacterState, Disposition, TurnContext
from .telemetry import Inspector, TurnTimings
from .window import DialogueWindow


@dataclass
class _Scene:
    """Shared by handles for one live character. No participant data survives restart."""

    audience: Audience = field(default_factory=Audience)
    version: int = 0
    interrupt: int = 0
    onset: tuple[str, int] | None = None
    live: CharacterState | None = None
    privacy_version: str | None = None
    active: TurnContext | None = None
    pending: dict[str, asyncio.Future[TurnResult]] = field(default_factory=dict)
    outputs: WeakSet[OutputCoordinator] = field(default_factory=WeakSet)
    workers: set[asyncio.Task] = field(default_factory=set)
    queued_greeting: str | None = None

    async def stop(self) -> None:
        self.interrupt += 1
        self.queued_greeting = None
        if self.active:
            self.active.preempted = True
            self.active.reply.stopped.set()
        for output in self.outputs:
            await output.interrupt()

    def check_display_audience(self, audience: Audience) -> None:
        # Onset and endpoint may be processed by different handles on this scene.
        if not audience.unknown_present and any(
            output.presentation is not None for output in self.outputs
        ):
            raise ValueError("player displays require a public audience")

    async def observe(
        self, event: Event, audience: Audience, *, public_reaction=False
    ) -> tuple[int, int]:
        changed = self.audience != audience
        if changed:
            self.audience = audience
            self.version += 1
        tracking_change = event.type in {"presence.left", "presence.entered"} or (
            isinstance(event.payload, Position) and event.payload.confidence < 0.6
        )
        if (
            changed
            or event.type == "speech.started"
            or (tracking_change and not public_reaction)
            or isinstance(event.payload, Control)
            and event.payload.command == "pause"
            or ((self.active and self.active.event.type == "tick") or self.queued_greeting)
            and isinstance(event.payload, TextInput)
        ):
            await self.stop()
        return self.version, self.interrupt


@dataclass
class _Writer:
    """One writer per database. Playback receipts may arrive during any turn."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    generating: MemoryRepository | None = None


_writers: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path], _Writer] = (
    WeakValueDictionary()
)
_scenes: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path, str], _Scene] = (
    WeakValueDictionary()
)


class Runtime:
    @classmethod
    @asynccontextmanager
    async def open(
        cls,
        character: CharacterDefinition,
        llm: LLMProvider,
        *,
        session_id: str,
        db_path: Path | None = None,
        clock: Callable[[], float] = monotonic,
        game: GameIndex | None = None,
        rolling_summary: bool = False,
        auto_reflect: bool = True,
    ) -> AsyncIterator[Self]:
        if db_path is None:
            yield cls(
                character,
                llm,
                session_id=session_id,
                clock=clock,
                game=game,
                rolling_summary=rolling_summary,
            )
            return
        with MemoryRepository(db_path) as memory:
            async with AsyncSqliteSaver.from_conn_string(str(memory.checkpoint_path)) as saver:
                runtime = cls(
                    character,
                    llm,
                    session_id=session_id,
                    memory=memory,
                    checkpointer=saver,
                    clock=clock,
                    auto_reflect=auto_reflect,
                    game=game,
                    rolling_summary=rolling_summary,
                )
                try:
                    yield runtime
                finally:
                    await runtime.flush_reflection()
                    runtime._scene.outputs.discard(runtime.output)
                    runtime._scene = _Scene()

    def __init__(
        self,
        character: CharacterDefinition,
        llm: LLMProvider,
        *,
        session_id: str,
        capacity: int = 64,
        memory: MemoryRepository | None = None,
        checkpointer: AsyncSqliteSaver | None = None,
        clock: Callable[[], float] = monotonic,
        game: GameIndex | None = None,
        rolling_summary: bool = False,
        auto_reflect: bool = True,
    ):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.scope = MemoryScope(session_id=session_id, character_id=character.id)
        self.thread_id = self.scope.thread_id
        self.memory = memory
        self.clock = clock
        self._behavior = character.behavior
        self._run_id = str(uuid4())
        self.last_node_ms: dict[str, float] = {}
        self.inspector = Inspector()
        self.graph = build_graph(
            GraphDeps(
                character, llm, self.last_node_ms, memory, checkpointer, self.inspector, game
            )
        )
        self.avatar = character.presentation.avatar
        self._voice_id = character.presentation.voice_id
        self._language = character.language
        self._voice_visit = None
        self._writer = _Writer()
        self._scene = _Scene()
        if memory:
            key = (asyncio.get_running_loop(), memory.path)
            self._writer = _writers.setdefault(key, self._writer)
            self._scene = _scenes.setdefault((*key, self.thread_id), self._scene)
        self._lock = self._writer.lock
        self._results: dict[str, TurnResult] = {}
        riddles = self._behavior.public_riddles
        self.riddles = RiddleGame(riddles, character.language) if riddles else None
        self.window = DialogueWindow() if rolling_summary else None
        self.output = OutputCoordinator(
            capacity,
            self._acknowledge
            if self.window or memory or riddles or self._behavior.object_reactions
            else None,
        )
        self._scene.outputs.add(self.output)
        self.timings = TurnTimings()
        self._recent: deque[str] = deque(maxlen=4)
        self._audience_version = self._scene.version
        self._interrupt = self._scene.interrupt
        self._privacy_version = memory.privacy_version(session_id) if memory else None
        self.state = self._restore()
        self._auto_reflect = auto_reflect
        self.pending_reflection: ReflectionProposal | None = None
        self._worker: asyncio.Task | None = None
        self.camera_status = "off"
        self.objects = ObjectFocus(self._behavior.object_reactions)
        self._object_turn = None
        self._public_turn = None
        self._arrivals: ArrivalMatcher | SessionFaces | None = None
        self._quest_stage = None
        self._named_greeting: tuple[str, tuple[str, str]] | None = None
        self._camera_reader: asyncio.Task | None = None
        self._camera_done = asyncio.Event()

    def _acknowledge(self, ack):
        if ack.turn_id == self._public_turn and ack.status != "segment.started":
            self._public_turn = None
        if (
            self._object_turn
            and ack.turn_id == self._object_turn[0]
            and ack.status != "segment.started"
        ):
            _, rule = self._object_turn
            self._object_turn = None
            if rule.hold_s and ack.status == "segment.completed":
                self.objects.mark(rule, self.clock())
        if isinstance(self._arrivals, ArrivalMatcher):
            self._arrivals.acknowledge_stage(ack, self.scope.character_id, self.clock())
        if isinstance(self._arrivals, Introductions):
            self._arrivals.delivered(ack, self.clock(), self.scope.character_id)
        if self.memory:
            (self._writer.generating or self.memory).acknowledge(self.scope, ack)
        if self.riddles:
            self.riddles.acknowledge(ack, self._scene.interrupt)
        if self.window:
            self.window.acknowledge(ack)

    def _solo_visit(self):
        if (
            self._arrivals
            and self.camera_status == "active"
            and len(self.state.tracks) == 1
            and not self.state.overflow
            and self.state.attention.track_id is not None
        ):
            return self._arrivals.visit(self.clock())
        return None

    async def disable_camera(self) -> None:
        """Stop accepting observations before waiting for cognitive cleanup."""
        if self._camera_reader is not None:
            self.camera_status = "off"
            self._camera_reader.cancel()
            await self._camera_done.wait()

    def observe_objects(self, detections: list[Detection]):
        if self.camera_status == "active":
            self.objects.observe(detections, self.clock())
            self._focus_object()

    def _focus_object(self):
        now = self.clock()
        self.objects.expire(now)
        self.objects.update_speech(
            now, busy=bool(self._scene.onset) or self.output.speech_pending
        )
        if screen := self.output.presentation:
            free = not (self.state.paused or self.state.speaking or self._scene.onset)
            screen.focus_object(self.objects.gaze if free else None)

    async def check_arrival(self):
        """Withdraw a named greeting if its visit, consent or camera is gone."""
        self._focus_object()
        if self._object_turn:
            turn, rule = self._object_turn
            lost = not self.objects.gaze or self.objects.target.label != rule.label
            if self.camera_status != "active" or (lost and not rule.hold_s):
                self._object_turn = None
                await self.output.cancel(turn)
        if isinstance(self._arrivals, Introductions):
            self._arrivals.expire()
        if not self._named_greeting:
            return
        turn, visit = self._named_greeting
        if self._arrivals and self._arrivals.visit(self.clock()) == visit:
            return
        self._named_greeting = None
        await self.output.cancel(turn)
        screen = self.output.presentation
        if screen and screen.frame.turn_id == turn and screen.frame.segment_id:
            screen.cancel(turn)

    async def watch_camera(
        self, provider: VisionProvider, *, arrivals: ArrivalMatcher | SessionFaces | None = None
    ) -> None:
        """Consume semantic changes only. Provider failure leaves speech available."""
        if self._camera_reader is not None:
            raise RuntimeError("camera already active")
        if arrivals is not None and (
            arrivals.session != self.scope.session_id
            or (
                isinstance(arrivals, ArrivalMatcher)
                and (self.memory is None or arrivals.store.repository.path != self.memory.path)
            )
            or (isinstance(arrivals, SessionFaces) and not self.riddles)
        ):
            raise ValueError("arrival matcher outside runtime scope")
        self._arrivals = arrivals
        tracks: set[str] = set()

        async def read():
            async with aclosing(provider.events()) as source:
                async for event in source:
                    if self.camera_status != "active":
                        return
                    if event.type not in {
                        "presence.entered",
                        "presence.left",
                        "attention.changed",
                    }:
                        raise ValueError("unexpected vision event")
                    key = event.payload.track_id
                    if event.type == "presence.entered":
                        if len(tracks) >= 32 or event.payload.participant_id:
                            raise ValueError("expected anonymous presence")
                        tracks.add(key)
                    elif key not in tracks:
                        raise ValueError("unknown camera track")
                    await self.handle(event)
                    if event.type == "presence.left":
                        tracks.discard(key)

        self._camera_done.clear()
        self.camera_status = "active"
        await self.interrupt("camera enabled")

        async def monitor():
            while True:
                await asyncio.sleep(0.1)
                await self.check_arrival()

        guard = asyncio.create_task(monitor()) if arrivals or self.objects.rules else None
        self._camera_reader = asyncio.create_task(read())
        try:
            await self._camera_reader
            self.camera_status = "off"
        except asyncio.CancelledError:
            self.camera_status = "off"
            if asyncio.current_task().cancelling():
                raise
        except Exception:  # noqa: BLE001 - camera diagnostics can contain private data
            self.camera_status = "failed"
        finally:
            if guard:
                guard.cancel()
                await asyncio.gather(guard, return_exceptions=True)
            self.objects.clear()
            if arrivals:
                arrivals.close()
                self._arrivals = None
            await self.check_arrival()
            try:
                for key in tracks:
                    await self.handle(
                        Event(
                            session_id=self.scope.session_id,
                            character_id=self.scope.character_id,
                            event_id=str(uuid4()),
                            type="presence.left",
                            payload={"track_id": key},
                        )
                    )
            finally:
                self._camera_reader = None
                self._camera_done.set()

    def _restore(self) -> CharacterState:
        latest = self.memory.latest(self.scope) if self.memory else None
        saved = self.memory.disposition(self.scope) if self.memory else None
        baseline = self._behavior.starting_affect
        now = self.clock()
        return CharacterState(
            character_id=self.scope.character_id,
            session_id=self.scope.session_id,
            run_id=self._run_id,
            revision=latest.state_revision if latest else 0,
            turn_id=latest.turn_id if latest else None,
            status=latest.status if latest else "idle",
            baseline=baseline,
            mood=saved.mood if saved else baseline,
            affect=saved.affect if saved else baseline,
            paused=saved.paused if saved else False,
            proactive=self._behavior.proactive,
            cooldown_s=self._behavior.greeting_cooldown_seconds,
            stable_s=self._behavior.arrival_delay_seconds,
            updated_at=now,
            next_greeting=now + (saved.cooldown_remaining if saved else 0),
        )

    async def refresh_privacy(self) -> None:
        """Discard cached authority and pending input after organizer deletion."""
        if self.memory and self._scene.live:
            version = self.memory.privacy_version(self.scope.session_id)
            if version != self._scene.privacy_version:
                await self._scene.stop()
                self._scene.audience = Audience()
                self._scene.version += 1
                self._scene.onset = None
                self._scene.live = None
                self._scene.privacy_version = version

    async def _refresh(self) -> None:
        await self.refresh_privacy()
        invalidate = self._scene.version != self._audience_version
        if self.memory:
            version = self.memory.privacy_version(self.scope.session_id)
            latest = self.memory.latest(self.scope)
            live = self._scene.live
            turn = latest.turn_id if latest else None
            if version != self._privacy_version or turn != self.state.turn_id:
                invalidate = True
                self.state = self._restore()
            if live and live.turn_id == turn and self._scene.privacy_version == version:
                self.state = live.model_copy(update={"run_id": self._run_id})
            self._privacy_version = version
        if invalidate or self._interrupt != self._scene.interrupt:
            await self.output.interrupt()
        if invalidate:
            self._recent.clear()
            if self.window:
                self.window.clear()
        self._audience_version = self._scene.version
        self._interrupt = self._scene.interrupt

    async def run_timer(
        self,
        stop: asyncio.Event,
        *,
        interval_s: float = 1.0,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        """Coalesce idle work. Never queue timer tasks behind an active turn."""
        if not 0.1 <= interval_s <= 60:
            raise ValueError("timer interval must be between 0.1 and 60 seconds")
        while not stop.is_set():
            await sleep(interval_s)
            if stop.is_set():
                return
            if self._lock.locked() or not self.output.free:
                continue
            state = self._scene.live or self.state
            if (
                not state.tracks
                and not (self.riddles and self.riddles.opening_due)
                and not self.objects.pending(self.clock())
                and state.expression == "idle"
                and state.baseline == state.affect == state.mood
            ):
                continue
            tick = Event(
                event_id=str(uuid4()),
                session_id=self.scope.session_id,
                character_id=self.scope.character_id,
                type="tick",
                payload={},
            )
            await self.handle(tick, audience=self._scene.audience)

    def _receipt(self, event: Event) -> TurnResult | None:
        if self.memory:
            return self.memory.receipt(self.scope, event.event_id) or self.memory.interrupted(
                self.scope, event.event_id, self.state.revision
            )
        return self._results.get(event.event_id)

    @property
    def interruption_epoch(self) -> int:
        """Media consumers use this to reject late recognition results."""
        return self._scene.interrupt

    async def interrupt(self, reason: str) -> None:
        """Revoke the current generation and all outstanding presentation work."""
        await self._scene.stop()

    def speech_epoch(self, start_id: str) -> int | None:
        onset = self._scene.onset
        return onset[1] if onset and onset[0] == start_id else None

    async def finish_speech(self, start_id: str, text: str = "") -> TurnResult | None:
        """An endpoint can only settle its own onset, even across unrelated ticks."""
        async with self._lock:
            await self._refresh()
            epoch = self.speech_epoch(start_id)
            if epoch is None:
                return None
            final = bool(text.strip()) and epoch == self._scene.interrupt
            event = Event(
                event_id=str(uuid4()),
                session_id=self.scope.session_id,
                character_id=self.scope.character_id,
                type="speech.final" if final else "speech.ended",
                payload={"text": text} if final else {},
            )
            version = (self._scene.version, self._scene.interrupt)
            return await self._turn(event, self._scene.audience, version)

    def _playing_public_reaction(self):
        # Both the opening question and the cat warning are public. A named
        # greeting still belongs to a specific visit and must stop on loss.
        return bool(
            self._public_turn
            and self._scene.queued_greeting == self._public_turn
            and self.output.speech_pending
            and self.camera_status == "active"
            and self.memory is None
            and self._scene.audience == Audience()
        )

    async def handle(self, event: Event, *, audience: Audience | None = None) -> TurnResult:
        if (event.character_id, event.session_id) != (
            self.scope.character_id,
            self.scope.session_id,
        ):
            raise ValueError("event outside runtime scope")
        await self.refresh_privacy()
        audience = audience.model_copy(deep=True) if audience else Audience()
        self._scene.check_display_audience(audience)
        pending = self._scene.pending
        if existing := pending.get(event.event_id):
            # A retry joins the original outcome, including failure. Changed
            # listeners must still revoke speech before we wait for that turn.
            if audience != self._scene.audience:
                await self._scene.observe(event, audience)
            return await asyncio.shield(existing)
        if receipt := self._receipt(event):
            return receipt

        outcome = pending[event.event_id] = asyncio.get_running_loop().create_future()
        try:
            version = await self._scene.observe(
                event, audience, public_reaction=self._playing_public_reaction()
            )
            # Bind before waiting for the writer. A stop during the graph must
            # also invalidate recognition that has yet to start.
            if event.type == "speech.started":
                self._scene.onset = (event.event_id, version[1])
                self._voice_visit = (event.event_id, self._solo_visit())
            async with self._lock:
                self.inspector.recalled = 0
                started = monotonic()
                result = await self._turn(event, audience, version)
                self.inspector.history.append(
                    {
                        "revision": result.state_revision,
                        "event": event.type,
                        "status": result.status,
                        "ms": round(1000 * (monotonic() - started), 2),
                    }
                )
            outcome.set_result(result)
            return result
        except BaseException as exc:
            outcome.set_exception(exc)
            outcome.exception()  # Observe failures even when there were no retries.
            raise
        finally:
            del pending[event.event_id]

    async def _turn(
        self, event: Event, audience: Audience, version: tuple[int, int]
    ) -> TurnResult:
        self._scene.check_display_audience(audience)
        turn_id = None
        live = self._arrivals
        introductions = isinstance(live, Introductions)
        guests = isinstance(live, SessionFaces)
        input_line = isinstance(event.payload, TextInput) and event.payload.addressed
        solo = self._solo_visit() if live and input_line and audience == Audience() else None
        if event.type == "speech.final":
            onset = self._scene.onset
            if not onset or self._voice_visit != (onset[0], solo):
                solo = None

        def current_visit():
            return (
                version == (self._scene.version, self._scene.interrupt)
                and self._arrivals is live
            )

        introduction = None
        if (
            solo
            and introductions
            and not solo[1]
            and not self.state.paused
            and "speak" in self._behavior.affordances
        ):
            answer = await live.answer(
                event.payload.text,
                self.clock,
                current_visit,
                self.scope.character_id,
                self._language,
            )
            if answer:
                introduction, solo = answer
        try:
            with self.memory.transaction() if self.memory else nullcontext():
                await self._refresh()
                receipt = self._receipt(event)
                if receipt:
                    return receipt
                if not self.output.free:
                    raise BufferError("drain Runtime.actions() before sending another event")

                turn_id = self.output.begin(self._run_id)
                if (
                    self.output.presentation
                    and version == (self._scene.version, self._scene.interrupt)
                    and event.type in {"text.input", "speech.final"}
                    and event.payload.addressed
                ):
                    self.output.presentation.thinking(turn_id)
                proposals: list[str] = []

                async def publish(segment: SpeechSegment):
                    if version != (self._scene.version, self._scene.interrupt):
                        return
                    if not self.output.free:
                        raise BufferError("output queue full")
                    action = envelope("speech.segment", segment)
                    if self.memory:
                        self.memory.propose(self.scope, event.event_id, action, streaming=True)
                    else:
                        self._results[event.event_id] = TurnResult(
                            turn_id=turn_id,
                            status="idle",
                            state_revision=self.state.revision,
                            action_ids=tuple(proposals),
                        )
                    await self.output.submit(action)

                def envelope(kind, payload) -> ActionEnvelope:
                    action = ActionEnvelope(
                        action_id=str(uuid4()),
                        run_id=self._run_id,
                        turn_id=turn_id,
                        character_id=self.scope.character_id,
                        sequence=len(proposals) + 1,
                        type=kind,
                        payload=payload,
                    )
                    proposals.append(action.action_id)
                    return action

                # Count explicit unknown listeners before narrowing permissions.
                # A low-confidence track alone does not imply a second person.
                listeners = max(
                    len(self.state.tracks),
                    len(audience.known_ids) + int(audience.unknown_present),
                )
                audience = self.state.effective_audience(audience, event)
                window = self.window
                if window and not Policy.allowed_visibility(
                    audience, f"private:{audience.speaker_id}"
                ):
                    window.clear()
                    window = None
                recent = tuple(self._recent) if not audience.unknown_present else ()
                reply = ReplyStream(self._voice_id, publish, self.clock, self._scene.workers)
                self.timings = reply.timings
                visit = self._solo_visit() if event.type == "tick" else None
                if visit and not visit[1] and introductions:
                    introduction = live.question(self._language)
                dialogue = ()
                token = None
                if (
                    solo
                    and (solo[1] or guests)
                    and current_visit()
                    and self._solo_visit() == solo
                    and not self.state.paused
                ):
                    visit = solo
                    token = live.token() if introductions else None
                    if token:
                        dialogue = tuple(
                            live.store.dialogue(
                                live.session,
                                self.scope.character_id,
                                token,
                                query=event.payload.text,
                            )
                        )
                encounter = (
                    live.encounter(self.scope.character_id, self.clock())
                    if visit and visit[1] and not guests
                    else None
                )
                reaction = None
                # Leave a new arrival time to receive a personal greeting first.
                waiting = (
                    self.state.tracks
                    and not self.state.greeted
                    and (
                        self.state.occupied_since is None
                        or self.clock() - self.state.occupied_since < self.state.stable_s + 2
                    )
                )
                if (
                    event.type == "tick"
                    and not self.output.speech_pending
                    and not self._scene.onset
                ):
                    pending = self.objects.pending(self.clock())
                    if pending and (pending.hold_s or not waiting):
                        reaction = pending
                context = TurnContext(
                    event,
                    audience,
                    self.state,
                    self.clock(),
                    reply,
                    recent,
                    window=window,
                    listeners=listeners,
                    arrival_name=visit[1] if visit else None,
                    introduction=introduction,
                    reaction=reaction,
                    encounter=encounter,
                    riddles=self.riddles if not live or guests else None,
                    awaiting_match=visit is None
                    and (introductions or (guests and len(self.state.tracks) == 1 and waiting)),
                    defer_greeting=self._playing_public_reaction()
                    or bool(reaction and reaction.hold_s),
                    dialogue=dialogue,
                    buffered=bool(token or encounter or (guests and visit)),
                )
                if version != (self._scene.version, self._scene.interrupt):
                    context.preempted = True
                self.last_node_ms.clear()
                self._scene.active = context
                self._writer.generating = self.memory
                try:
                    with tracing_context(enabled=False):
                        await self.graph.ainvoke(
                            {"character": self.state.workflow(), "turn_id": turn_id},
                            config={"configurable": {"thread_id": self.thread_id}},
                            context=context,
                            durability="exit" if self.graph.checkpointer else None,
                        )
                finally:
                    self._writer.generating = None
                    self._scene.active = None
                updated = context.character
                current = version == (self._scene.version, self._scene.interrupt)
                public_opening = (
                    context.proactive
                    and context.riddle_line is not None
                    and context.riddle_line.opening
                    and self.memory is None
                )
                if context.reacting and reaction != self.objects.pending(self.clock()):
                    current = False
                if (
                    (encounter or (guests and visit))
                    and not context.reacting
                    and not public_opening
                    and self._solo_visit() != visit
                ):
                    current = False
                    await self.output.cancel(turn_id)
                if token:
                    if not current or self._solo_visit() != solo or live.token() != token:
                        current = False
                        await self.output.cancel(turn_id)
                    else:
                        live.store.append_line(
                            live.session,
                            self.scope.character_id,
                            token,
                            event.event_id,
                            "player",
                            event.payload.text,
                        )
                if updated.status == "rejected":
                    await self.output.cancel(turn_id)
                cues = []
                if current and context.valid and context.buffered:
                    if len(reply.buffer) > self.output.free:
                        raise BufferError("buffered speech exceeds available capacity")
                    for segment in reply.buffer:
                        action = envelope("speech.segment", segment)
                        if self.memory:
                            self.memory.propose(
                                self.scope, event.event_id, action, streaming=False
                            )
                        cues.append(action)
                # The screen receives tracking changes directly via update_state.
                # While playback owns the consumer, queuing them too can fill
                # the output queue and make the camera reader abort the line.
                live_tracking = (
                    self.output.presentation is not None
                    and self.output.speech_pending
                    and event.type in {"presence.entered", "presence.left", "attention.changed"}
                )
                if (
                    current
                    and updated.status != "rejected"
                    and event.type != "text.input"
                    and not live_tracking
                ):
                    if self.state.expression != updated.expression and self.output.free > len(
                        cues
                    ):
                        cues.append(
                            envelope(
                                "expression.set",
                                ExpressionSet(
                                    expression=updated.expression,
                                    intensity=updated.affect.arousal,
                                ),
                            )
                        )
                    target = updated.attention
                    if self.state.attention != target and self.output.free > len(cues):
                        cues.append(
                            envelope(
                                "attention.look_at",
                                LookAt(
                                    x=target.x, y=target.y, active=target.track_id is not None
                                ),
                            )
                        )
                result = TurnResult(
                    turn_id=turn_id,
                    status=updated.status,
                    state_revision=updated.revision,
                    action_ids=tuple(proposals),
                )
                record = self._observation(event, audience)
                if self.memory:
                    self.memory.commit_turn(
                        self.scope,
                        event.event_id,
                        result,
                        record,
                        Disposition.snapshot(updated),
                    )
                else:
                    self._results[event.event_id] = result

            self.state = self._scene.live = updated
            if current and self.output.presentation:
                self._focus_object()
                self.output.presentation.update_state(updated)
            # Another onset can arrive while the graph is running.
            if (
                event.type in {"speech.ended", "speech.final"}
                and self._scene.onset
                and self._scene.onset[1] <= version[1]
            ):
                self._scene.onset = None
            self._scene.privacy_version = self._privacy_version
            if current and context.reacting and context.valid:
                if not reaction.hold_s:
                    self.objects.mark(reaction, self.clock())
                else:
                    self._public_turn = turn_id
                self._object_turn = (turn_id, reaction)
                self._scene.queued_greeting = turn_id
            elif current and public_opening and context.valid:
                self._public_turn = turn_id
            elif (
                current
                and (context.proactive or token or encounter or (guests and visit and visit[1]))
                and context.valid
                and visit
            ):
                self._quest_stage = context.quest_stage
                self._named_greeting = (turn_id, visit)
            if current and context.riddle_line:
                self.riddles.opening_due = False
                line = context.riddle_line
                if line.introduction:
                    self.riddles.last_name = line.introduction
                    if guests:
                        key = self.riddles.face_slot(line.introduction)
                        live.remember(solo, key, line.introduction, self.clock())
                elif guests and visit and visit[1]:
                    self.riddles.last_name = visit[1]
                if line.offer:
                    self.riddles.expect(turn_id, version[1], line)
            for action in cues:
                await self.output.submit(action)
                if action.type == "speech.segment":
                    reply.mark_segment()
            if current and context.proactive and context.valid:
                self._scene.queued_greeting = result.turn_id
            if (
                current
                and isinstance(event.payload, TextInput)
                and event.payload.addressed
                and not event.payload.remember
                and audience.speaker_id
                and Policy.allowed_visibility(audience, f"private:{audience.speaker_id}")
            ):
                if window:
                    if context.valid:
                        window.append(
                            event.payload.text, [] if context.restricted_reply else cues
                        )
                else:
                    self._recent.append(event.payload.text)
            self._schedule_reflection(event, result)
            return result
        except BaseException:
            if turn_id:
                await self.output.cancel(turn_id)
            raise
        finally:
            if turn_id:
                self.output.finish(turn_id)

    @staticmethod
    def _observation(event: Event, audience: Audience) -> MemoryRecord | None:
        payload = event.payload
        if isinstance(payload, Outcome):
            owner = payload.subject_id
            text, kind, origin = payload.outcome, "observation", "game"
        elif (
            isinstance(payload, TextInput)
            and payload.addressed
            and payload.remember
            and audience.speaker_id
            and Policy.allowed_visibility(audience, f"private:{audience.speaker_id}")
        ):
            owner = audience.speaker_id
            text, kind, origin = payload.text, "player_claim", "player"
        else:
            return None
        return MemoryRecord(
            session_id=event.session_id,
            character_id=event.character_id,
            subject_ids=(owner,),
            source_event_id=event.event_id,
            text=text,
            observed_at=event.observed_at,
            kind=kind,
            provenance=origin,
            visibility=f"private:{owner}",
        )

    def _schedule_reflection(self, event: Event, result: TurnResult) -> None:
        self.pending_reflection = None
        if not self.memory or not isinstance(event.payload, Outcome):
            return
        self.pending_reflection = ReflectionProposal(
            session_id=event.session_id,
            character_id=event.character_id,
            turn_id=result.turn_id,
            source_event_id=event.event_id,
        )
        if self._auto_reflect and (not self._worker or self._worker.done()):
            self._worker = asyncio.create_task(self._reflect_when_idle())

    async def _reflect_when_idle(self) -> None:
        await asyncio.sleep(0)
        proposal = self.pending_reflection
        if proposal and not self._lock.locked():
            await self.apply_reflection(proposal, self.state.revision)

    async def flush_reflection(self) -> None:
        if self._worker:
            await self._worker
            self._worker = None

    async def apply_reflection(
        self, proposal: ReflectionProposal, expected_revision: int
    ) -> bool:
        if not self.memory:
            return False
        async with self._lock:
            with self.memory.transaction():
                applied = consolidate(self.memory, self.scope, proposal, expected_revision)
            if self.pending_reflection == proposal:
                self.pending_reflection = None
            return applied

    async def actions(self) -> AsyncIterator[ActionEnvelope]:
        """Drain current-audience proposals once. Never rehydrate them on restart."""
        while True:
            await self._refresh()
            await self.check_arrival()
            action = self.output.pop()
            if action is None:
                return
            if (
                self._arrivals
                and self._named_greeting
                and action.turn_id == self._named_greeting[0]
                and action.type == "speech.segment"
            ):
                revoked = self.output.cancellation(action)
                if self._quest_stage:
                    self._arrivals.expect_stage(action, self._quest_stage, revoked)
                if isinstance(self._arrivals, Introductions):
                    self._arrivals.sending(action, self._named_greeting[1], revoked)
            yield action
