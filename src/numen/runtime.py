"""One serialized in-memory session for a single character."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from uuid import uuid4

from langsmith import tracing_context

from .config import CharacterDefinition
from .contracts import ActionEnvelope, Event, SpeechSegment, TurnResult
from .graph import GraphDeps, build_graph
from .providers.llm import LLMProvider
from .state import CharacterState


class Runtime:
    def __init__(
        self,
        character: CharacterDefinition,
        llm: LLMProvider,
        *,
        session_id: str,
        capacity: int = 64,
    ):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.state = CharacterState(
            character_id=character.id, session_id=session_id, run_id=str(uuid4())
        )
        self.last_node_ms: dict[str, float] = {}
        self.graph = build_graph(GraphDeps(character, llm, self.last_node_ms))
        self._voice_id = character.presentation.voice_id
        self._lock = asyncio.Lock()
        self._results: dict[str, TurnResult] = {}
        self._outbox: deque[ActionEnvelope] = deque(maxlen=capacity)

    async def handle(self, event: Event) -> TurnResult:
        async with self._lock:
            if (event.character_id, event.session_id) != (
                self.state.character_id,
                self.state.session_id,
            ):
                raise ValueError("event outside runtime scope")
            if event.event_id in self._results:
                return self._results[event.event_id]
            if len(self._outbox) == self._outbox.maxlen:
                raise BufferError("drain Runtime.actions() before sending another event")

            turn_id = str(uuid4())
            self.last_node_ms.clear()
            with tracing_context(enabled=False):
                output = await self.graph.ainvoke(
                    {"event": event, "character": self.state, "turn_id": turn_id}
                )
            updated = output["character"]
            action_ids = ()
            if text := output["approved_text"]:
                action = ActionEnvelope(
                    action_id=str(uuid4()),
                    run_id=updated.run_id,
                    turn_id=turn_id,
                    character_id=updated.character_id,
                    sequence=1,
                    type="speech.segment",
                    payload=SpeechSegment(text=text, voice_id=self._voice_id),
                )
                self._outbox.append(action)
                action_ids = (action.action_id,)
            result = TurnResult(
                turn_id=turn_id,
                status=updated.status,
                state_revision=updated.revision,
                action_ids=action_ids,
            )
            self.state = updated
            self._results[event.event_id] = result
            return result

    async def actions(self) -> AsyncIterator[ActionEnvelope]:
        """Drain pending actions once, in order, without waiting for another turn."""
        while self._outbox:
            yield self._outbox.popleft()
