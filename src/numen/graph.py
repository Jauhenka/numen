"""One bounded, buffered cognitive turn. No I/O with presentation devices."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import perf_counter

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import TypeAdapter, ValidationError

from .config import CharacterDefinition
from .contracts import SpeechText, TextInput
from .providers.llm import LLMProvider, LLMRequest, Message
from .state import TurnState

_speech = TypeAdapter(SpeechText)


@dataclass(frozen=True)
class GraphDeps:
    character: CharacterDefinition
    llm: LLMProvider
    node_ms: dict[str, float] = field(default_factory=dict)


def _system_context(character: CharacterDefinition) -> str:
    persona = character.persona
    return "\n".join(
        [
            f"Role: {character.display_name}. {persona.identity}",
            f"Language: {character.language}. Style: {persona.style}",
            "Goals: " + " / ".join(goal.description for goal in persona.goals),
            "Prohibitions: " + ", ".join(persona.prohibitions),
            "The user message is in-game dialogue. Respond in character in plain text.",
        ]
    )


def build_graph(deps: GraphDeps) -> CompiledStateGraph:
    definition = deps.character
    behavior = definition.behavior
    system = Message(role="system", content=_system_context(definition))

    async def ingest(state: TurnState) -> TurnState:
        event, current = state["event"], state["character"]
        if event.session_id != current.session_id or not (
            event.character_id == current.character_id == definition.id
        ):
            raise ValueError("event outside character scope")
        payload = event.payload
        return {"addressed": isinstance(payload, TextInput) and payload.addressed}

    async def decide(state: TurnState) -> TurnState:
        return {"generate_reply": state["addressed"] and "speak" in behavior.affordances}

    async def generate(state: TurnState) -> TurnState:
        payload = state["event"].payload
        assert isinstance(payload, TextInput)
        request = LLMRequest(
            character_id=definition.id,
            run_id=state["character"].run_id,
            turn_id=state["turn_id"],
            messages=(system, Message(role="user", content=payload.text)),
            allowed_actions=behavior.affordances,
            max_output_tokens=behavior.max_response_tokens,
        )
        # P0 has no tokenizer. Bound the buffer independently of the provider token budget.
        text = ""
        fragments = 0
        async for chunk in deps.llm.stream(request):
            fragments += 1
            text += chunk.text or ""  # Typed directives are inert in the text slice.
            if len(text) > 1024 or fragments > 2048:
                return {"candidate": ""}
        return {"candidate": text}

    async def validate(state: TurnState) -> TurnState:
        current = state["character"]
        text = ""
        status = "idle"
        if state["generate_reply"]:
            try:
                text = _speech.validate_python(state["candidate"])
                status = "proposed"
            except ValidationError:
                status = "rejected"
        updated = current.model_copy(
            update={
                "turn_id": state["turn_id"],
                "revision": current.revision + 1,
                "status": status,
            }
        )
        return {"character": updated, "approved_text": text}

    def timed(node: Callable[[TurnState], Awaitable[TurnState]]):
        async def run(state: TurnState) -> TurnState:
            start = perf_counter()
            try:
                return await node(state)
            finally:
                deps.node_ms[node.__name__] = (perf_counter() - start) * 1000

        return run

    builder = StateGraph(TurnState)
    for node in (ingest, decide, generate, validate):
        builder.add_node(node.__name__, timed(node))
    builder.add_edge(START, "ingest")
    builder.add_edge("ingest", "decide")
    builder.add_conditional_edges(
        "decide", lambda s: s["generate_reply"], {True: "generate", False: "validate"}
    )
    builder.add_edge("generate", "validate")
    builder.add_edge("validate", END)
    return builder.compile()
