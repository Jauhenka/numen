"""Serialized turns with optional local SQLite persistence."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import Self
from uuid import uuid4
from weakref import WeakValueDictionary

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langsmith import tracing_context

from .config import CharacterDefinition
from .contracts import ActionEnvelope, Event, SpeechSegment, TextInput, TurnResult
from .graph import GraphDeps, build_graph
from .memory import MemoryRecord, MemoryRepository, MemoryScope
from .policy import Audience, Policy
from .providers.llm import LLMProvider
from .state import CharacterState, TurnContext

# SQLite permits one writer. Share that turn lock across handles on this event loop.
_writers: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, Path], asyncio.Lock] = (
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
    ) -> AsyncIterator[Self]:
        if db_path is None:
            yield cls(character, llm, session_id=session_id)
            return
        with MemoryRepository(db_path) as memory:
            async with AsyncSqliteSaver.from_conn_string(str(memory.checkpoint_path)) as saver:
                yield cls(
                    character, llm, session_id=session_id, memory=memory, checkpointer=saver
                )

    def __init__(
        self,
        character: CharacterDefinition,
        llm: LLMProvider,
        *,
        session_id: str,
        capacity: int = 64,
        memory: MemoryRepository | None = None,
        checkpointer: AsyncSqliteSaver | None = None,
    ):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.scope = MemoryScope(session_id=session_id, character_id=character.id)
        self.thread_id = self.scope.thread_id
        self.memory = memory
        self._run_id = str(uuid4())
        self.state = self._restore()
        self.last_node_ms: dict[str, float] = {}
        self.graph = build_graph(
            GraphDeps(character, llm, self.last_node_ms, memory, checkpointer)
        )
        self._voice_id = character.presentation.voice_id
        self._lock = asyncio.Lock()
        if memory:
            self._lock = _writers.setdefault(
                (asyncio.get_running_loop(), memory.path), self._lock
            )
        self._results: dict[str, TurnResult] = {}
        self._outbox: deque[ActionEnvelope] = deque(maxlen=capacity)
        self._audience = Audience()
        self._recent: deque[str] = deque(maxlen=4)
        self._privacy_version = memory.privacy_version(session_id) if memory else None

    def _restore(self) -> CharacterState:
        latest = self.memory.latest(self.scope) if self.memory else None
        return CharacterState(
            character_id=self.scope.character_id,
            session_id=self.scope.session_id,
            run_id=self._run_id,
            revision=latest.state_revision if latest else 0,
            turn_id=latest.turn_id if latest else None,
            status=latest.status if latest else "idle",
        )

    def _refresh(self, audience: Audience) -> None:
        invalidate = self._audience != audience
        if self.memory:
            version = self.memory.privacy_version(self.scope.session_id)
            current = self._restore()
            if version != self._privacy_version or current.turn_id != self.state.turn_id:
                invalidate = True
            self._privacy_version = version
            self.state = current
        if invalidate:
            self._outbox.clear()
            self._recent.clear()
        self._audience = audience

    async def handle(self, event: Event, *, audience: Audience | None = None) -> TurnResult:
        audience = audience.model_copy(deep=True) if audience else Audience()
        async with self._lock:
            if (event.character_id, event.session_id) != (
                self.scope.character_id,
                self.scope.session_id,
            ):
                raise ValueError("event outside runtime scope")
            with self.memory.transaction() if self.memory else nullcontext():
                self._refresh(audience)
                if self.memory:
                    receipt = self.memory.receipt(self.scope, event.event_id)
                else:
                    receipt = self._results.get(event.event_id)
                if receipt:
                    return receipt
                if len(self._outbox) == self._outbox.maxlen:
                    raise BufferError("drain Runtime.actions() before sending another event")

                turn_id = str(uuid4())
                self.last_node_ms.clear()
                context = TurnContext(event, audience, tuple(self._recent))
                with tracing_context(enabled=False):
                    output = await self.graph.ainvoke(
                        {"character": self.state.model_dump(), "turn_id": turn_id},
                        config={"configurable": {"thread_id": self.thread_id}},
                        context=context,
                        durability="exit" if self.graph.checkpointer else None,
                    )
                updated = CharacterState.model_validate(output["character"])
                action = None
                if context.approved_text:
                    action = ActionEnvelope(
                        action_id=str(uuid4()),
                        run_id=updated.run_id,
                        turn_id=turn_id,
                        character_id=updated.character_id,
                        sequence=1,
                        type="speech.segment",
                        payload=SpeechSegment(
                            text=context.approved_text, voice_id=self._voice_id
                        ),
                    )
                result = TurnResult(
                    turn_id=turn_id,
                    status=updated.status,
                    state_revision=updated.revision,
                    action_ids=(action.action_id,) if action else (),
                )
                owner = self._private_speaker(event, audience)
                if self.memory:
                    if owner and event.payload.remember:
                        self._remember(event, owner)
                    self.memory.commit_turn(self.scope, event.event_id, result)
                else:
                    self._results[event.event_id] = result

            # Do not expose proposals until the domain transaction commits.
            self.state = updated
            if owner and not event.payload.remember:
                self._recent.append(event.payload.text)
            if action:
                self._outbox.append(action)
            return result

    @staticmethod
    def _private_speaker(event: Event, audience: Audience) -> str | None:
        payload, owner = event.payload, audience.speaker_id
        if (
            isinstance(payload, TextInput)
            and payload.addressed
            and owner
            and Policy.allowed_visibility(audience, f"private:{owner}")
        ):
            return owner
        return None

    def _remember(self, event: Event, owner: str) -> None:
        payload = event.payload
        if self.memory and isinstance(payload, TextInput):
            self.memory.record(
                MemoryRecord(
                    session_id=event.session_id,
                    character_id=event.character_id,
                    subject_ids=(owner,),
                    source_event_id=event.event_id,
                    text=payload.text,
                    observed_at=event.observed_at,
                    kind="player_claim",
                    provenance="player",
                    visibility=f"private:{owner}",
                )
            )

    async def actions(self) -> AsyncIterator[ActionEnvelope]:
        """Drain current-audience proposals once. Never rehydrate them on restart."""
        while self._outbox:
            self._refresh(self._audience)
            if not self._outbox:
                return
            yield self._outbox.popleft()
