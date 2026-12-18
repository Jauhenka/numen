import asyncio
from pathlib import Path

import pytest

from numen.config import load_character
from numen.contracts import DeliveryAck, Event
from numen.policy import Audience
from numen.providers.llm import FakeLLM, LLMChunk, LocalLLM
from numen.runtime import Runtime

ORACLE = load_character(Path(__file__).resolve().parents[2] / "characters/oracle")
ORDER = Audience(
    known_ids=("a",), speaker_id="a", unknown_present=False, verified_roles={"a": ("order",)}
)


def line(text="Hello", event_id="one"):
    return Event(
        event_id=event_id,
        session_id="game",
        character_id="oracle",
        type="text.input",
        payload={"text": text},
    )


def ack(action, status="segment.completed", end=None):
    return DeliveryAck(
        turn_id=action.turn_id, action_id=action.action_id, status=status, delivered_end=end
    )


class Paused:
    def __init__(self):
        self.ready = asyncio.Event()
        self.finish = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.closed = asyncio.Event()
        self.now = 0.0

    async def stream(self, request):
        self.request = request
        try:
            self.now = 0.25
            yield LLMChunk(text="First")
            self.now = 0.5
            yield LLMChunk(text=".")
            self.ready.set()
            try:
                await self.finish.wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                await self.finish.wait()
            self.now = 1.0
            yield LLMChunk(text="Second.")
        finally:
            self.closed.set()


async def test_first_segment_precedes_final_chunk():
    model = Paused()
    game = Runtime(ORACLE, model, session_id="game", clock=lambda: model.now)
    task = asyncio.create_task(game.handle(line()))
    await asyncio.wait_for(model.ready.wait(), 3)
    try:
        (first,) = [a async for a in game.actions()]
        assert first.payload.text == "First." and not task.done()
    finally:
        model.finish.set()
        result = await task
    (second,) = [a async for a in game.actions()]
    assert second.payload.text == "Second."
    assert [first.sequence, second.sequence] == [1, 2]
    assert (first.action_id, second.action_id) == result.action_ids
    assert game.timings.ttft_ms == 250
    assert game.timings.segment_ms == [500, 1000]


async def test_restricted_turn_is_buffered_or_not_retrieved():
    model = Paused()
    game = Runtime(ORACLE, model, session_id="game")
    task = asyncio.create_task(game.handle(line("Янтарный ключ"), audience=ORDER))
    await asyncio.wait_for(model.ready.wait(), 3)
    try:
        assert "тайник" in model.request.messages[1].content
        assert not [a async for a in game.actions()]
    finally:
        model.finish.set()
        await task
    assert [a.payload.text async for a in game.actions()] == ["First.", "Second."]


@pytest.mark.parametrize("explicit", [True, False])
async def test_barge_in_drops_late_chunks(explicit):
    model = Paused()
    game = Runtime(ORACLE, model, session_id="game")
    task = asyncio.create_task(game.handle(line()))
    await asyncio.wait_for(model.ready.wait(), 3)
    try:
        (first,) = [a async for a in game.actions()]
        if explicit:
            await game.interrupt("player")
        else:
            await asyncio.wait_for(
                game.handle(
                    Event(
                        event_id="start",
                        session_id="game",
                        character_id="oracle",
                        type="speech.started",
                        payload={},
                    )
                ),
                3,
            )
        await asyncio.wait_for(model.cancelled.wait(), 3)
        await asyncio.wait_for(task, 3)
        cancel = [a for a in [a async for a in game.actions()] if a.type == "speech.cancel"]
        assert len(cancel) == 1 and cancel[0].turn_id == first.turn_id
        assert cancel[0].sequence > first.sequence
    finally:
        model.finish.set()
    await asyncio.wait_for(model.closed.wait(), 3)
    assert not [a async for a in game.actions()]


async def test_partial_delivery_only_is_recorded(tmp_path):
    path = tmp_path / "session.sqlite"
    model = FakeLLM([LLMChunk(text="Remember this. Discard this.")])
    async with Runtime.open(ORACLE, model, session_id="game", db_path=path) as game:
        result = await game.handle(line())
        first = await anext(game.actions())
        await game.output.ack(ack(first, "segment.started"))
        await game.interrupt("stop")
        partial = ack(first, "segment.cancelled", 8)
        await game.output.ack(partial)
        await game.output.ack(partial)
        await game.output.ack(ack(first))
        assert not [a async for a in game.actions() if a.type == "speech.segment"]
    async with Runtime.open(ORACLE, model, session_id="game", db_path=path) as game:
        assert game.memory.deliveries(game.scope, result.turn_id) == [partial]
        assert len(result.action_ids) == 2
    assert b"Discard this" not in path.read_bytes()


@pytest.mark.parametrize("confirmed", [True, False])
async def test_restart_does_not_replay_confirmed_or_uncertain_audio(tmp_path, confirmed):
    path = tmp_path / "game.sqlite"
    model = Paused()
    async with Runtime.open(ORACLE, model, session_id="game", db_path=path) as game:
        task = asyncio.create_task(game.handle(line()))
        await asyncio.wait_for(model.ready.wait(), 3)
        try:
            first = await anext(game.actions())
            if confirmed:
                await game.output.ack(ack(first))
        finally:
            task.cancel()
            model.finish.set()
            with pytest.raises(asyncio.CancelledError):
                await task
    replacement = FakeLLM([LLMChunk(text="Do not repeat.")])
    async with Runtime.open(ORACLE, replacement, session_id="game", db_path=path) as restored:
        assert (await restored.handle(line())).turn_id == first.turn_id
        assert not [a async for a in restored.actions()]
        assert not replacement.request_count
        receipts = restored.memory.deliveries(restored.scope, first.turn_id)
        assert receipts == ([ack(first, end=len(first.payload.text))] if confirmed else [])


@pytest.mark.parametrize(
    "url",
    [
        "https://remote.example/v1",
        "http://localhost.example",
        "http://127.0.0.1@remote.example",
        "http://127.0.0.1:80/?x",
        "http://0.0.0.0",
    ],
)
def test_offline_profile_rejects_external_provider(url):
    with pytest.raises(ValueError, match="loopback"):
        LocalLLM(model="default_model", base_url=url)


async def test_local_stream_uses_loopback_settings_and_ignores_reasoning():
    import json

    import httpx

    def respond(req):
        assert str(req.url) == "http://127.0.0.1:8080/v1/chat/completions"
        body = json.loads(req.content)
        assert body["model"] == "default_model" and body["stream"] is True
        assert body["max_tokens"] == 42 and body["chat_template_kwargs"] == {
            "enable_thinking": False
        }
        assert body["messages"][-1] == {"role": "user", "content": "Hello"}
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{"reasoning":"private"}}]}\n\ndata: {"choices":[{"delta":{"content":"Да."}}]}\n\ndata: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":70}}\n\ndata: [DONE]\n\n',
        )

    llm = LocalLLM(model="default_model", max_tokens=42, transport=httpx.MockTransport(respond))
    game = Runtime(ORACLE, llm, session_id="game")
    await game.handle(line())
    assert [a.payload.text async for a in game.actions()] == ["Да."]
    assert llm.usage == (70, 2)


@pytest.mark.parametrize(
    "status,data",
    [
        (307, ""),
        (200, "data: {}\n"),
        (200, 'data: {"choices":[{"delta":{"content":"unfinished"}}]}\n\n'),
        (200, "data: " + "x" * 65537),
    ],
)
async def test_local_failure_is_redacted_and_never_redirects(status, data):
    import httpx

    calls = []

    def respond(req):
        calls.append(str(req.url))
        return httpx.Response(status, headers={"location": "https://remote.example"}, text=data)

    llm = LocalLLM(model="default_model", transport=httpx.MockTransport(respond))
    game = Runtime(ORACLE, llm, session_id="game")
    with pytest.raises(RuntimeError, match="model provider failed"):
        await game.handle(line())
    assert len(calls) == 1
    assert not [a async for a in game.actions()]


async def test_inflight_duplicate_joins_original_receipt():
    model = Paused()
    game = Runtime(ORACLE, model, session_id="game")
    original = asyncio.create_task(game.handle(line()))
    await asyncio.wait_for(model.ready.wait(), 3)
    duplicate = asyncio.create_task(game.handle(line()))
    await asyncio.sleep(0)
    model.finish.set()
    assert await original == await duplicate


async def test_delivery_ack_survives_another_handle_generating(tmp_path):
    db = tmp_path / "session.sqlite"
    model = Paused()
    first = FakeLLM([LLMChunk(text="First.")])
    async with (
        Runtime.open(ORACLE, first, session_id="game", db_path=db) as one,
        Runtime.open(ORACLE, model, session_id="game", db_path=db) as two,
    ):
        await one.handle(line())
        action = await anext(one.actions())
        task = asyncio.create_task(two.handle(line(event_id="two")))
        await asyncio.wait_for(model.ready.wait(), 3)
        try:
            await one.output.ack(ack(action))
        finally:
            model.finish.set()
            await task
        assert one.memory.deliveries(one.scope, action.turn_id) == [ack(action, end=6)]


async def test_restricted_output_waits_for_validated_turn_commit(tmp_path, monkeypatch):
    model = FakeLLM([LLMChunk(text="Private.")])
    async with Runtime.open(
        ORACLE, model, session_id="game", db_path=tmp_path / "game.sqlite"
    ) as game:
        visible = []
        original = game.memory.commit_turn

        def commit(*args):
            visible.append(game.output.ready.is_set())
            original(*args)

        monkeypatch.setattr(game.memory, "commit_turn", commit)
        await game.handle(line("Янтарный ключ"), audience=ORDER)
        assert visible == [False]
        assert [a.payload.text async for a in game.actions()] == ["Private."]


async def test_partial_provider_failure_never_retries_or_interrupts_new_turn(tmp_path):
    class Broken:
        async def stream(self, request):
            yield LLMChunk(text="First.")
            raise ValueError("secret")

    db = tmp_path / "game.sqlite"
    async with Runtime.open(ORACLE, Broken(), session_id="game", db_path=db) as game:
        with pytest.raises(RuntimeError, match="model provider failed"):
            await game.handle(line())
        assert not [a async for a in game.actions()]
    llm = FakeLLM([LLMChunk(text="New.")])
    async with Runtime.open(ORACLE, llm, session_id="game", db_path=db) as game:
        await game.handle(line(event_id="new"), audience=ORDER)
        stale = await game.handle(line())
        assert stale.status == "idle" and llm.request_count == 1
        assert [a.payload.text async for a in game.actions()] == ["New."]


async def test_queue_overflow_is_reported_as_backpressure():
    game = Runtime(ORACLE, FakeLLM([LLMChunk(text="One. Two.")]), session_id="game", capacity=1)
    with pytest.raises(BufferError):
        await game.handle(line())
    assert not [a async for a in game.actions()]


async def test_never_more_than_two_stubborn_providers():
    calls = []
    signal, release = asyncio.Event(), asyncio.Event()

    class Stubborn:
        async def stream(self, request):
            calls.append(request.turn_id)
            signal.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            yield LLMChunk(text="Stale.")

    game = Runtime(ORACLE, Stubborn(), session_id="game")
    try:
        for event_id in ("first", "second"):
            signal.clear()
            task = asyncio.create_task(game.handle(line(event_id=event_id)))
            await asyncio.wait_for(signal.wait(), 3)
            await game.interrupt("stop")
            await asyncio.wait_for(task, 3)
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(game.handle(line(event_id="third")), 3)
        assert len(calls) == 2
    finally:
        release.set()
    await asyncio.sleep(0)
    assert not [a async for a in game.actions()]


async def test_volatile_receipts_are_bounded_and_preserve_confirmed_prefix():
    provider = FakeLLM([LLMChunk(text="Привет.")])
    game = Runtime(ORACLE, provider, session_id="game", capacity=1)
    for i in range(4):
        await game.handle(line(event_id=str(i)))
        segment = await anext(game.actions())
        await game.output.ack(ack(segment, "segment.started", 3))
        await game.interrupt("stop")
        await game.output.ack(ack(segment, "segment.cancelled"))
        await game.output.ack(ack(segment))
        assert game.output.receipts == (ack(segment, "segment.cancelled", 3),)
        assert (await anext(game.actions())).type == "speech.cancel"


async def test_replay_does_not_accumulate_outstanding_playback(tmp_path, capsys):
    import json

    from numen.replay import replay

    path = tmp_path / "long.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "at_s": i,
                    "type": "text.input",
                    "event_id": str(i),
                    "payload": {"text": "Hello"},
                }
            )
            + "\n"
            for i in range(70)
        )
    )
    await replay(path, ORACLE, FakeLLM([LLMChunk(text="Do not play.")]), "game", None)
    output = capsys.readouterr().out
    assert len(output.splitlines()) == 70 and "Do not play" not in output


async def test_http_stream_closes_on_runtime_interrupt():
    import httpx

    closed, waiting = asyncio.Event(), asyncio.Event()

    class Bytes(httpx.AsyncByteStream):
        async def __aiter__(self):
            for byte in 'data: {"choices":[{"delta":{"content":"Да."}}]}\n\n'.encode():
                yield bytes([byte])
            waiting.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    llm = LocalLLM(transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Bytes())))
    game = Runtime(ORACLE, llm, session_id="game")
    task = asyncio.create_task(game.handle(line()))
    await asyncio.wait_for(waiting.wait(), 3)
    assert (await anext(game.actions())).payload.text == "Да."
    await game.interrupt("stop")
    await asyncio.wait_for(closed.wait(), 3)
    await asyncio.wait_for(task, 3)
    assert [a.type async for a in game.actions()] == ["speech.cancel"]


@pytest.mark.parametrize("completed", [True, False])
async def test_coordinator_never_readmits_old_speech(completed):
    game = Runtime(ORACLE, FakeLLM([LLMChunk(text="First.")]), session_id="game", capacity=1)
    await game.handle(line())
    action = await anext(game.actions())
    if completed:
        await game.output.ack(ack(action))
        await game.interrupt("stop")
    else:
        await game.output.cancel(action.turn_id)
        assert game.output.pop().type == "speech.cancel"
        await game.output.ack(ack(action, "segment.cancelled"))
        await game.output.cancel("t2")
        await game.output.cancel("t3")
        action = action.model_copy(update={"sequence": 2, "action_id": "late"})
    await game.output.submit(action)
    assert game.output.pop() is None


async def test_coordinator_rejects_previous_run_after_restart(tmp_path):
    path = tmp_path / "game.sqlite"
    llm = FakeLLM([LLMChunk(text="Hello.")])
    async with Runtime.open(ORACLE, llm, session_id="game", db_path=path) as game:
        await game.handle(line())
        old = await anext(game.actions())
        await game.output.ack(ack(old))
    async with Runtime.open(ORACLE, llm, session_id="game", db_path=path) as restarted:
        await restarted.output.submit(old)
        assert not [a async for a in restarted.actions()]


@pytest.mark.parametrize("failed", [True, False])
async def test_inflight_duplicate_with_changed_audience_never_inherits_recent_dialogue(failed):
    ready, release = asyncio.Event(), asyncio.Event()
    requests = []

    class Provider:
        async def stream(self, request):
            requests.append(request)
            if len(requests) == 2:
                ready.set()
                await release.wait()
                if failed:
                    raise RuntimeError("stopped")
            yield LLMChunk(text="Personal." if len(requests) > 1 else "Hi.")

    game = Runtime(ORACLE, Provider(), session_id="game")
    await game.handle(line("Only for A."), audience=ORDER)
    await game.output.ack(ack(await anext(game.actions())))
    other = Audience(known_ids=("b",), speaker_id="b", unknown_present=False)
    repeat = line("Repeat?", event_id="two")
    first = asyncio.create_task(game.handle(repeat, audience=ORDER))
    await asyncio.wait_for(ready.wait(), 3)
    second = asyncio.create_task(game.handle(repeat, audience=other))
    await asyncio.sleep(0)
    release.set()
    results = await asyncio.gather(first, second, return_exceptions=True)
    assert len(requests) == 2
    assert not [a async for a in game.actions()]
    assert results[0] == results[1]
    await game.handle(line("Another?", event_id="three"), audience=other)
    assert "Only for A." not in str(requests[-1].messages)
