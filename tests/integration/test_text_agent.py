import asyncio
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml
from langgraph.graph.state import CompiledStateGraph

from numen.config import load_character
from numen.contracts import ActionEnvelope, Event
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime

PACKS = Path(__file__).resolve().parents[2] / "characters"
NOW = datetime(2026, 12, 18, 18, 5, tzinfo=UTC)


def event(event_id="line-1", character="oracle", kind="text.input", **payload):
    return Event(
        event_id=event_id,
        session_id="game-01",
        character_id=character,
        type=kind,
        observed_at=NOW,
        payload=payload,
    )


def runtime_for(llm, character="oracle"):
    return Runtime(load_character(PACKS / character), llm, session_id="game-01")


async def test_text_turn_routes_through_graph():
    llm = FakeLLM([LLMChunk(text="Я "), LLMChunk(text="помню.")])
    runtime = runtime_for(llm)
    assert isinstance(runtime.graph, CompiledStateGraph)
    result = await runtime.handle(event(text="Помнишь?", addressed=True))

    assert llm.request_count == 1
    (request,) = llm.requests
    assert request.messages[-1].role == "user"
    assert request.messages[-1].content == "Помнишь?"
    assert request.allowed_actions == ("speak", "wait")
    assert request.max_output_tokens == 150
    assert result.status == "proposed"
    assert result.state_revision == runtime.state.revision == 1
    (action,) = [action async for action in runtime.actions()]
    assert action.type == "speech.segment"
    assert action.sequence == 1
    assert action.payload.text == "Я помню."
    assert action.payload.voice_id == "oracle_01"
    assert action.character_id == "oracle"
    assert action.run_id == request.run_id
    assert action.turn_id == result.turn_id == request.turn_id
    assert result.action_ids == (action.action_id,)
    assert ActionEnvelope.model_validate_json(action.model_dump_json()) == action


async def test_irrelevant_tick_does_not_call_llm():
    llm = FakeLLM([LLMChunk(text="Unexpected")])
    runtime = runtime_for(llm)
    result = await runtime.handle(event(kind="tick"))
    assert result.status == "idle"
    assert result.action_ids == ()
    assert llm.request_count == 0
    assert [a async for a in runtime.actions()] == []


async def test_duplicate_event_is_not_dispatched_twice():
    llm = FakeLLM([LLMChunk(text="Однажды.")])
    runtime = runtime_for(llm)
    line = event(text="Сколько раз?")
    first, duplicate = await asyncio.gather(runtime.handle(line), runtime.handle(line))
    assert duplicate == first
    assert llm.request_count == 1
    assert runtime.state.revision == 1
    assert [a.action_id async for a in runtime.actions()] == list(first.action_ids)
    assert await runtime.handle(line) == first
    assert [a async for a in runtime.actions()] == []


async def test_switch_character_pack_changes_context():
    llm = FakeLLM([LLMChunk(text="Слушаю.")])
    for character in ("oracle", "radio_operator"):
        await runtime_for(llm, character).handle(event(character=character, text="Кто здесь?"))
    oracle, radio = llm.requests
    assert (oracle.character_id, radio.character_id) == ("oracle", "radio_operator")
    assert oracle.messages[0].role == radio.messages[0].role == "system"
    assert "guardian of oaths" in oracle.messages[0].content
    assert "night radio operator" in radio.messages[0].content
    assert "guardian of oaths" not in radio.messages[0].content
    assert "oracle_01" not in oracle.messages[0].content


@pytest.mark.parametrize("field", ["asset", "lore"])
@pytest.mark.parametrize("escape", ["../private.txt", "link.txt", "absolute"])
def test_pack_path_cannot_escape(tmp_path, field, escape):
    private = tmp_path / "private.txt"
    private.write_text("Outside pack")
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / "link.txt").symlink_to(private)
    path = str(private) if escape == "absolute" else escape
    data = yaml.safe_load((PACKS / "oracle/pack.yaml").read_text())
    if field == "asset":
        data["presentation"]["asset"] = path
    else:
        data["knowledge"]["sources"] = [{"path": path, "access": "public"}]
    (pack / "pack.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="outside|escape"):
        load_character(pack)


async def test_unaddressed_input_never_generates():
    llm = FakeLLM([LLMChunk(text="Unexpected")])
    runtime = runtime_for(llm)
    result = await runtime.handle(event(text="Side conversation", addressed=False))
    assert result.status == "idle"
    assert llm.request_count == 0
    assert [a async for a in runtime.actions()] == []


@pytest.mark.parametrize("scope", [{"session_id": "another"}, {"character_id": "other"}])
async def test_wrong_scope_is_rejected_before_deduplication(scope):
    llm = FakeLLM([LLMChunk(text="OK")])
    runtime = runtime_for(llm)
    line = event(text="Hello")
    await runtime.handle(line)
    with pytest.raises(ValueError, match="scope"):
        await runtime.handle(line.model_copy(update=scope))
    assert llm.request_count == 1


async def test_typed_directive_fragments_do_not_become_speech():
    llm = FakeLLM([LLMChunk(text="Wait"), LLMChunk(directive="joy"), LLMChunk(text=".")])
    runtime = runtime_for(llm)
    await runtime.handle(event(text="Ready?"))
    assert [a.payload.text async for a in runtime.actions()] == ["Wait."]


@pytest.mark.parametrize("reply", ["   ", "x" * 1025, "unsafe\x1b[2J", "split\nline"])
async def test_invalid_reply_is_not_dispatched(reply):
    runtime = runtime_for(FakeLLM([LLMChunk(text=reply)]))
    result = await runtime.handle(event(text="Hello"))
    assert result.status == "rejected"
    assert [a async for a in runtime.actions()] == []


@pytest.mark.parametrize("payload", [{"text": " "}, {"text": "x" * 4097}, {"command": "mute"}])
def test_rejects_invalid_text_payload(payload):
    with pytest.raises(ValueError):
        event(**payload)


@pytest.mark.parametrize("path", ["pack.yaml", "missing.txt"])
def test_invalid_pack_file(tmp_path, path):
    root = tmp_path / "pack"
    root.mkdir()
    manifest = root / "pack.yaml"
    original = PACKS / "oracle/pack.yaml"
    if path == "pack.yaml":
        manifest.symlink_to(original)
    else:
        data = yaml.safe_load(original.read_text())
        data["presentation"]["asset"] = path
        manifest.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="outside|escape|missing"):
        load_character(root)


async def test_wait_only_pack_does_not_generate(tmp_path):
    shutil.copytree(PACKS / "oracle/lore", tmp_path / "lore")
    data = yaml.safe_load((PACKS / "oracle/pack.yaml").read_text())
    data["behavior"]["affordances"] = ["wait"]
    (tmp_path / "pack.yaml").write_text(yaml.safe_dump(data))
    llm = FakeLLM([LLMChunk(text="Unexpected")])
    runtime = Runtime(load_character(tmp_path), llm, session_id="game-01")
    assert (await runtime.handle(event(text="Hello"))).status == "idle"
    assert llm.request_count == 0


def test_chunk_cannot_mix_text_and_directives():
    with pytest.raises(ValueError):
        LLMChunk(text="hello", directive="joy")


async def test_multiple_turns_are_ordered_and_bounded():
    runtime = runtime_for(FakeLLM([LLMChunk(text="Answer")]))
    first, second = await asyncio.gather(
        runtime.handle(event("a", text="A")), runtime.handle(event("b", text="B"))
    )
    assert (first.state_revision, second.state_revision) == (1, 2)
    assert first.turn_id != second.turn_id
    assert [a.turn_id async for a in runtime.actions()] == [first.turn_id, second.turn_id]
    assert runtime.last_node_ms.keys() == {"ingest", "decide", "generate", "validate"}
    assert all(t >= 0 for t in runtime.last_node_ms.values())


async def test_full_outbox_never_overwrites_an_action():
    llm = FakeLLM([LLMChunk(text="Answer")])
    runtime = Runtime(load_character(PACKS / "oracle"), llm, session_id="game-01", capacity=1)
    first = await runtime.handle(event("a", text="A"))
    with pytest.raises(BufferError):
        await runtime.handle(event("b", text="B"))
    assert llm.request_count == 1
    assert (await runtime.handle(event("a", text="A"))) == first
    assert [a.turn_id async for a in runtime.actions()] == [first.turn_id]
    assert (await runtime.handle(event("b", text="B"))).state_revision == 2


async def test_offline_turn_disables_environment_tracing(monkeypatch):
    import socket

    from langsmith import get_tracing_context

    def deny(*args, **kwargs):
        pytest.fail("unexpected network access")

    class CheckingProvider:
        async def stream(self, request):
            assert get_tracing_context()["enabled"] is False
            yield LLMChunk(text="Here.")

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    runtime = runtime_for(CheckingProvider())
    result = await runtime.handle(event(text="Hello"))
    assert result.status == "proposed"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("display_name", "\x1b[2J"),
        ("mock_replies", ["unsafe\x1b[2J", "split\nline"]),
        ("schema_version", True),
    ],
)
def test_pack_rejects_unsafe_or_malformed_fields(tmp_path, key, value):
    data = yaml.safe_load((PACKS / "oracle/pack.yaml").read_text())
    data[key] = value
    (tmp_path / "pack.yaml").write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=key):
        load_character(tmp_path)


@pytest.mark.parametrize("coordinate", ["valence", "arousal", "dominance"])
def test_affect_requires_numbers_and_accepts_integer_endpoints(tmp_path, coordinate):
    shutil.copytree(PACKS / "oracle/lore", tmp_path / "lore")
    data = yaml.safe_load((PACKS / "oracle/pack.yaml").read_text())
    manifest = tmp_path / "pack.yaml"
    affect = data["behavior"]["starting_affect"]
    affect[coordinate] = 1
    manifest.write_text(yaml.safe_dump(data))
    assert getattr(load_character(tmp_path).behavior.starting_affect, coordinate) == 1
    affect[coordinate] = True
    manifest.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match=coordinate):
        load_character(tmp_path)
