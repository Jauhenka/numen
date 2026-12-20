import json

import pytest

from numen.contracts import DeliveryAck, Event
from numen.lab import GUEST, OWNER, Case, fixture, seed, turn
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime


def reply(text):
    return [LLMChunk(text=text)]


async def say(game, n, audience=OWNER):
    return await turn(game, Case("test", f"line-{n}", audience), str(n))


async def test_note_is_incremental_private_and_never_printed():
    model = FakeLLM(
        *([reply("Hello.")] * 6),
        reply("first note."),
        reply("Seven."),
        reply("Eight."),
        reply("updated note."),
        reply("Nine."),
    )
    game = Runtime(fixture(), model, session_id="lab", rolling_summary=True)
    for i in range(9):
        _, answer, _ = await say(game, i)
        assert "note" not in answer
    notes = [r for r in model.requests if r.allowed_actions == ("wait",)]
    assert len(notes) == 2
    source = json.loads(notes[0].messages[1].content)
    assert source["older"] == [{"player": f"line-{i}", "character": "Hello."} for i in range(2)]
    assert json.loads(notes[1].messages[1].content)["previous"] == "first note."
    prompt = model.requests[-1].messages[1].content
    assert "updated note." in prompt and "line-3" not in prompt and "line-7" in prompt
    assert len(game.window.turns) == 5
    assert "updated note" not in json.dumps(game.inspector.snapshot(game))
    await say(game, 9, GUEST)
    assert len(model.requests[-1].messages) == 2
    assert not game.window.summary
    await say(game, 10)
    assert len(model.requests[-1].messages) == 2


@pytest.mark.parametrize("invalid", [[], reply("<invalid>")])
async def test_summary_failure_keeps_recent_and_answers(invalid):
    model = FakeLLM(*([reply("Hi.")] * 6), invalid, reply("Still here."))
    game = Runtime(fixture(), model, session_id="lab", rolling_summary=True)
    for i in range(7):
        _, answer, _ = await say(game, i)
    assert game.window.failures == 1 and len(game.window.turns) == 6
    assert answer == "Still here."
    assert "line-5" in model.requests[-1].messages[1].content


async def test_partial_and_cancelled_output_is_excluded():
    model = FakeLLM(reply("First. Unfinished."))
    game = Runtime(fixture(), model, session_id="lab", rolling_summary=True)
    await game.handle(
        Event(
            event_id="first",
            character_id="keeper",
            session_id="lab",
            type="text.input",
            payload={"text": "Question"},
        ),
        audience=OWNER,
    )
    async for a in game.actions():
        if a.type == "speech.segment":
            await game.output.ack(
                DeliveryAck(
                    turn_id=a.turn_id,
                    action_id=a.action_id,
                    status="segment.cancelled"
                    if "Unfinished" in a.payload.text
                    else "segment.completed",
                )
            )
    await say(game, 1)
    assert json.loads(model.requests[-1].messages[1].content) == {
        "kind": "recent_exchange",
        "player": "Question",
    }


async def test_window_excludes_retrieved_replies_and_resets_on_delete(tmp_path):
    path = tmp_path / "lab.sqlite"
    seed(path, 0)
    model = FakeLLM(reply("Sensitive value."))
    async with Runtime.open(
        fixture(), model, session_id="lab", db_path=path, rolling_summary=True
    ) as game:
        for i in range(7):
            await say(game, i)
        assert "Sensitive value" not in model.requests[6].messages[1].content
        assert game.window.summary
        game.memory.delete_subject("lab", "a")
        await say(game, 7)
        assert "Sensitive value" not in model.requests[-1].model_dump_json()
        assert not game.window.summary
        assert "line-6" not in model.requests[-1].model_dump_json()


async def test_interruption_stops_private_compaction():
    import asyncio

    started = asyncio.Event()
    stopped = asyncio.Event()

    class Slow:
        async def stream(self, request):
            if request.allowed_actions == ("wait",):
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            yield LLMChunk(text="Hi.")

    game = Runtime(fixture(), Slow(), session_id="lab", rolling_summary=True)
    for i in range(6):
        await say(game, i)
    pending = asyncio.create_task(say(game, 6))
    await asyncio.wait_for(started.wait(), 2)
    await game.interrupt("test")
    await asyncio.wait_for(stopped.wait(), 2)
    _, answer, _ = await asyncio.wait_for(pending, 2)
    assert not answer and not game.window.summary
    assert game.window.updates == 0


def test_utf8_window_keeps_latest_complete_turn():
    from numen.window import DialogueWindow

    window = DialogueWindow()
    window.summary = "Позывной Фрегат."
    for i in range(6):
        window.append(f"{i} " + "🌍" * 500, [])
    lines = window.items(900)
    assert len(lines) == 2
    assert sum(len(line.encode()) + 1 for line in lines) <= 900
    assert json.loads(lines[1])["player"].startswith("5 ")
