import asyncio
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest

from numen.config import load_character
from numen.contracts import Event
from numen.memory import MemoryScope
from numen.policy import Audience
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime
from numen.state import should_initiate

ROOT = Path(__file__).resolve().parents[2]
ORACLE = load_character(ROOT / "characters/oracle")
A = Audience(known_ids=("alice",), speaker_id="alice", unknown_present=False)
SCOPE = MemoryScope(session_id="game", character_id="oracle", subject_id="alice")


class Clock:
    now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def event(key, kind="tick", **data):
    return Event(
        session_id="game",
        character_id="oracle",
        event_id=key,
        type=kind,
        observed_at=datetime(2026, 12, 18, tzinfo=UTC),
        payload=data,
    )


def arrival(key="enter", track="t1", **kw):
    return event(key, "presence.entered", track_id=track, **kw)


def model():
    return FakeLLM([LLMChunk(text="Welcome.")])


async def drain(runtime):
    return [action async for action in runtime.actions()]


async def test_event_reaction_without_llm():
    clock, llm = Clock(), model()
    game = Runtime(ORACLE, llm, session_id="game", clock=clock)
    initial = game.state.affect
    await game.handle(arrival(x=0.8, y=-0.4))
    assert game.state.affect.arousal > initial.arousal
    assert game.state.attention.track_id == "t1"
    cues = await drain(game)
    assert {a.type for a in cues} == {"expression.set", "attention.look_at"}
    assert [a.sequence for a in cues] == [1, 2]
    assert next(a.payload.expression for a in cues if a.type == "expression.set") == "surprise"
    await game.handle(event("listen", "speech.started", track_id="t1"))
    assert game.state.expression == "listening"
    await game.handle(event("bye", "presence.left", track_id="t1"))
    assert game.state.attention.track_id is None
    clock.advance(3600)
    await game.handle(event("later"))
    assert game.state.affect.model_dump() == pytest.approx(initial.model_dump(), abs=1e-5)
    assert game.state.expression == "idle"
    assert llm.request_count == 0


async def test_proactive_once_per_encounter():
    clock, llm = Clock(), model()
    game = Runtime(ORACLE, llm, session_id="game", clock=clock)
    await game.handle(arrival())
    assert not should_initiate(game.state, event("early"), clock())
    clock.advance(2)
    assert should_initiate(game.state, event("ready"), clock())
    await game.handle(event("ready"))
    assert [a.payload.text for a in await drain(game) if a.type == "speech.segment"] == [
        "Welcome."
    ]
    assert "greet" in llm.requests[0].messages[-1].content.lower()
    assert "generate" in game.last_node_ms
    clock.advance(1)
    await game.handle(event("exit", "presence.left", track_id="t1"))
    await game.handle(arrival("next", "t2"))
    clock.advance(58)
    await game.handle(event("soon"))
    assert llm.request_count == 1
    clock.advance(1)
    await game.handle(event("again"))
    assert llm.request_count == 2
    clock.advance(300)
    await game.handle(arrival("repeat", "t2"))
    await game.handle(event("idle"))
    assert llm.request_count == 2


async def test_proactive_does_not_interrupt_human():
    clock, llm = Clock(), model()
    game = Runtime(ORACLE, llm, session_id="game", clock=clock)
    await game.handle(arrival())
    await game.handle(event("voice", "speech.started", track_id="t1"))
    clock.advance(120)
    await game.handle(event("due"))
    assert llm.request_count == 0
    await game.handle(event("words", "speech.final", text="Hello"))
    await game.handle(event("idle"))
    assert llm.request_count == 1
    assert llm.requests[0].messages[-1].content == "Hello"


async def test_pause_disables_initiative():
    clock, llm = Clock(), model()
    game = Runtime(ORACLE, llm, session_id="game", clock=clock)
    await game.handle(event("pause", "gm.command", command="pause"))
    await game.handle(arrival())
    clock.advance(90)
    await game.handle(event("paused"))
    assert llm.request_count == 0
    await game.handle(event("resume", "gm.command", command="resume"))
    await game.handle(event("unpaused"))
    assert llm.request_count == 1


def outcome(key="kept", outcome="promise.kept"):
    return event(key, "world.changed", outcome=outcome, subject_id="alice")


async def test_stale_reflection_does_not_overwrite_turn(tmp_path):
    db = tmp_path / "game.sqlite"
    async with Runtime.open(
        ORACLE, model(), session_id="game", db_path=db, auto_reflect=False
    ) as game:
        first = await game.handle(outcome(), audience=A)
        proposal = game.pending_reflection
        assert proposal is not None
        await game.handle(event("new", "text.input", text="Who are you?"), audience=A)
        before = game.state
        assert not await game.apply_reflection(proposal, first.state_revision)
        assert not await game.apply_reflection(proposal, before.revision)
        assert game.state == before
        assert not [m for m in game.memory.retrieve(SCOPE, "", A, 10) if m.relationship]


async def test_unknown_presence_does_not_replace_known_identity(tmp_path):
    async with Runtime.open(
        ORACLE, model(), session_id="game", db_path=tmp_path / "demo.sqlite"
    ) as game:
        await game.handle(arrival(participant_id="alice"), audience=A)
        await game.handle(
            event("spoken", "speech.final", text="I promise", remember=True), audience=A
        )
        assert game.state.last_known_speaker == "alice"
        await game.handle(arrival("guest", "unknown"))
        await game.handle(event("other", "speech.started", track_id="unknown"))
        assert game.state.attention.track_id == "unknown"
        assert game.state.last_known_speaker == "alice"
        await game.handle(event("final", "speech.final", text="Me too", remember=True))
        assert [m.text for m in game.memory.retrieve(SCOPE, "", A, 5)] == ["I promise"]


async def test_sourced_reflection_is_bounded_idempotent_and_private(tmp_path):
    llm = model()
    async with Runtime.open(
        ORACLE, llm, session_id="game", db_path=tmp_path / "db.sqlite"
    ) as game:
        await game.handle(
            event("say", "speech.final", text="I promise", remember=True), audience=A
        )
        assert game.pending_reflection is None
        for i in range(12):
            item = outcome(f"kept{i}")
            await game.handle(item, audience=A)
            await game.flush_reflection()
        await game.handle(item, audience=A)
        await game.flush_reflection()
        records = game.memory.retrieve(SCOPE, "", A, 100)
        (rel,) = [m for m in records if m.relationship]
        assert rel.relationship.trust == 1
        assert rel.source_ids == ("kept11",)
        assert not game.memory.retrieve(SCOPE, "", Audience(), 100)
        assert llm.request_count == 1
        await game.handle(outcome("broken", "promise.broken"), audience=A)
        await game.flush_reflection()
        (rel,) = [m for m in game.memory.retrieve(SCOPE, "", A, 100) if m.relationship]
        assert rel.relationship.trust < 1
        game.memory.delete_subject("game", "alice")
        assert not game.memory.retrieve(SCOPE, "", A, 100)


async def test_reflection_rechecks_revision_and_deletion_in_storage(tmp_path):
    db = tmp_path / "game.sqlite"
    async with (
        Runtime.open(ORACLE, model(), session_id="game", db_path=db, auto_reflect=False) as one,
        Runtime.open(ORACLE, model(), session_id="game", db_path=db, auto_reflect=False) as two,
    ):
        await one.handle(outcome(), audience=A)
        proposal = one.pending_reflection
        await two.handle(event("new"))
        assert not await one.apply_reflection(proposal, 1)
        await one.handle(outcome("next"), audience=A)
        proposal = one.pending_reflection
        one.memory.delete_subject("game", "alice")
        assert not await one.apply_reflection(proposal, 3)
        assert not one.memory.retrieve(SCOPE, "", A, 10)


async def test_persistent_mood_and_cooldown_without_live_identity(tmp_path):
    db = tmp_path / "game.sqlite"
    clock, llm = Clock(), model()
    async with Runtime.open(ORACLE, llm, session_id="game", db_path=db, clock=clock) as game:
        await game.handle(arrival(track="ephemeral42", participant_id="alice"), audience=A)
        clock.advance(2)
        await game.handle(event("greeting"), audience=A)
        assert llm.request_count == 1
        prior = game.state
        assert prior.mood != prior.baseline
        checkpoint = game.memory.checkpoint_path
    with sqlite3.connect(checkpoint) as conn:
        for table in ("checkpoints", "writes"):
            data = repr(conn.execute(f"SELECT * FROM {table}").fetchall())
            assert "alice" not in data and "ephemeral42" not in data
    async with Runtime.open(ORACLE, llm, session_id="game", db_path=db, clock=clock) as game:
        assert game.state.affect == prior.affect and game.state.mood == prior.mood
        assert game.state.attention.track_id is None and not game.state.tracks
        await game.handle(arrival("next"))
        clock.advance(2)
        await game.handle(event("soon"))
        assert llm.request_count == 1


async def test_speech_preempts_undrained_greeting():
    clock = Clock()
    game = Runtime(ORACLE, model(), session_id="game", clock=clock)
    await game.handle(arrival())
    clock.advance(2)
    await game.handle(event("hello"))
    await game.handle(event("stop", "speech.started"))
    assert not [a for a in await drain(game) if a.type == "speech.segment"]


async def test_speech_preempts_inflight_greeting():
    started, release = asyncio.Event(), asyncio.Event()

    class Paused:
        async def stream(self, request):
            started.set()
            await release.wait()
            yield LLMChunk(text="Too late")

    clock = Clock()
    game = Runtime(ORACLE, Paused(), session_id="game", clock=clock)
    await game.handle(arrival())
    clock.advance(2)
    pending = asyncio.create_task(game.handle(event("hello")))
    await asyncio.wait_for(started.wait(), 2)
    stop = asyncio.create_task(game.handle(event("stop", "speech.started")))
    await asyncio.sleep(0)
    release.set()
    result, _ = await asyncio.gather(pending, stop)
    assert not result.action_ids
    assert not [a for a in await drain(game) if a.type == "speech.segment"]


async def test_attention_smooths_coordinates_and_avoids_low_confidence():
    clock = Clock()
    game = Runtime(ORACLE, model(), session_id="game", clock=clock)
    await game.handle(arrival(confidence=0.1))
    clock.advance(2)
    assert game.state.attention.track_id is None
    assert not should_initiate(game.state, event("low"), clock())
    await game.handle(
        event("focus", "attention.changed", track_id="t1", x=1.0, y=-1.0, confidence=1)
    )
    assert 0 < game.state.attention.x < 1
    prior = game.state.attention.x
    clock.advance(1)
    await game.handle(event("smooth"))
    assert prior < game.state.attention.x <= 1
    assert -1 <= game.state.attention.y < 0


async def test_timer_advances_without_user_input_and_stops():
    clock, llm = Clock(), model()
    game = Runtime(ORACLE, llm, session_id="game", clock=clock)
    await game.handle(arrival())
    stop = asyncio.Event()

    async def wait(seconds):
        clock.advance(seconds)
        if clock() >= 4:
            stop.set()

    await game.run_timer(stop, interval_s=1.0, sleep=wait)
    assert llm.request_count == 1
    assert game.state.updated_at == 3
    assert len([a for a in await drain(game) if a.type == "speech.segment"]) == 1


async def test_greeting_does_not_receive_prior_private_claims(tmp_path):
    clock, llm = Clock(), model()
    async with Runtime.open(
        ORACLE, llm, session_id="game", db_path=tmp_path / "db.sqlite", clock=clock
    ) as game:
        await game.handle(
            event("old", "text.input", text="Private token", remember=True), audience=A
        )
        await game.handle(arrival(participant_id="alice"), audience=A)
        clock.advance(3)
        await game.handle(event("due"), audience=A)
        assert llm.request_count == 2
        assert "Private token" not in llm.requests[-1].model_dump_json()


async def test_unbound_arrival_invalidates_queued_private_action_even_with_stale_audience():
    game = Runtime(ORACLE, model(), session_id="game", clock=Clock())
    await game.handle(event("one", "text.input", text="Hello"), audience=A)
    await game.handle(arrival(), audience=A)
    assert not [a for a in await drain(game) if a.type == "speech.segment"]


async def test_duplicate_speech_start_does_not_cancel_a_later_turn():
    game = Runtime(ORACLE, model(), session_id="game", clock=Clock())
    start = event("voice", "speech.started")
    receipt = await game.handle(start)
    reply = await game.handle(event("line", "speech.final", text="Hi"))
    assert await game.handle(start) == receipt
    assert [a.turn_id for a in await drain(game) if a.type == "speech.segment"] == [
        reply.turn_id
    ]


async def test_direct_question_supersedes_queued_greeting():
    clock = Clock()
    game = Runtime(ORACLE, model(), session_id="game", clock=clock)
    await game.handle(arrival())
    clock.advance(3)
    await game.handle(event("greet"))
    answer = await game.handle(event("direct", "text.input", text="Hello"))
    assert [a.turn_id for a in await drain(game) if a.type == "speech.segment"] == [
        answer.turn_id
    ]


async def test_slow_greeting_yields_to_speech_before_provider_finishes():
    clock = Clock()
    started = asyncio.Event()
    release = asyncio.Event()

    class Slow:
        async def stream(self, request):
            started.set()
            await release.wait()
            yield LLMChunk(text="Too late")

    game = Runtime(ORACLE, Slow(), session_id="game", clock=clock)
    await game.handle(arrival())
    clock.advance(3)
    greeting = asyncio.create_task(game.handle(event("due")))
    await asyncio.wait_for(started.wait(), 2)
    try:
        await asyncio.wait_for(game.handle(event("interrupt", "speech.started")), 1)
        assert game.state.speaking
    finally:
        release.set()
        await greeting
    assert not [a for a in await drain(game) if a.type == "speech.segment"]


async def test_no_timer_churn_when_empty_and_settled():
    clock = Clock()
    game = Runtime(ORACLE, model(), session_id="game", clock=clock)
    stop = asyncio.Event()

    async def advance(seconds):
        clock.advance(seconds)
        if clock() >= 3:
            stop.set()

    await game.run_timer(stop, interval_s=1, sleep=advance)
    assert game.state.revision == 0


async def test_private_claim_cannot_authorize_relationship_and_source_replay(tmp_path):
    async with Runtime.open(
        ORACLE, model(), session_id="game", db_path=tmp_path / "g.sqlite", auto_reflect=False
    ) as game:
        first = await game.handle(outcome(), audience=A)
        proposal = game.pending_reflection
        assert await game.apply_reflection(proposal, first.state_revision)
        assert not await game.apply_reflection(proposal, first.state_revision)
        claim = await game.handle(
            event("claim", "speech.final", text="promise.kept", remember=True), audience=A
        )
        forged = proposal.model_copy(
            update={"turn_id": claim.turn_id, "source_event_id": "claim"}
        )
        assert not await game.apply_reflection(forged, claim.state_revision)
        assert [
            m.relationship.trust
            for m in game.memory.retrieve(SCOPE, "", A, 5)
            if m.relationship
        ] == [0.1]


async def test_low_confidence_relationship_cannot_seed_new_snapshot(tmp_path):
    from numen.memory import MemoryRecord
    from numen.state import Relationship

    async with Runtime.open(
        ORACLE, model(), session_id="game", db_path=tmp_path / "history.sqlite"
    ) as game:
        game.memory.record(
            MemoryRecord(
                session_id="game",
                character_id="oracle",
                subject_ids=("alice",),
                source_event_id="guess",
                kind="relationship",
                relationship=Relationship(trust=-0.9),
                confidence=0.1,
                provenance="game",
                visibility="private:alice",
                text="Uncertain",
                observed_at=datetime(2025, 1, 1, tzinfo=UTC),
            )
        )
        await game.handle(outcome(), audience=A)
        await game.flush_reflection()
        assert [
            m.relationship.trust
            for m in game.memory.retrieve(SCOPE, "", A, 5)
            if m.relationship
        ] == [0.1]


async def test_untracked_overflow_cannot_grant_private_access(tmp_path):
    llm = model()
    async with Runtime.open(
        ORACLE, llm, session_id="game", db_path=tmp_path / "private.sqlite"
    ) as game:
        await game.handle(
            event("private", "text.input", text="moonstone", remember=True), audience=A
        )
        for i in range(32):
            await game.handle(arrival(f"enter{i}", f"t{i}", participant_id="alice"), audience=A)
        await game.handle(arrival("overflow", "unknown"), audience=A)
        await game.handle(event("ask", "text.input", text="What do you know?"), audience=A)
        assert "moonstone" not in llm.requests[-1].model_dump_json()


async def test_private_track_mismatch_never_attributes_a_new_speaker(tmp_path):
    async with Runtime.open(
        ORACLE, model(), session_id="game", db_path=tmp_path / "guest.sqlite"
    ) as game:
        await game.handle(arrival(participant_id="alice"), audience=A)
        await game.handle(event("listen", "speech.started", track_id="other"), audience=A)
        await game.handle(
            event("words", "speech.final", text="Wrong attribution", remember=True), audience=A
        )
        assert game.memory.export("game")["memories"] == []


async def test_falling_track_confidence_invalidates_pending_private_output():
    game = Runtime(ORACLE, model(), session_id="game", clock=Clock())
    await game.handle(arrival(participant_id="alice"), audience=A)
    await game.handle(event("speak", "text.input", text="My promise?"), audience=A)
    await game.handle(
        event("lost", "attention.changed", track_id="t1", confidence=0.2), audience=A
    )
    assert not [a for a in await drain(game) if a.type == "speech.segment"]


def test_typed_arrival_cannot_disguise_itself_as_departure():
    with pytest.raises(ValueError):
        Event(
            session_id="game",
            character_id="oracle",
            event_id="bad",
            type="presence.left",
            payload=arrival().payload,
        )


@pytest.mark.parametrize("loss", ["reused", "departed", "rebound", "lost_confidence"])
async def test_ambiguous_final_never_inherits_another_players_context(tmp_path, loss):
    llm = model()
    async with Runtime.open(
        ORACLE, llm, session_id="game", db_path=tmp_path / "scene.sqlite"
    ) as game:
        await game.handle(arrival(participant_id="alice"), audience=A)
        await game.handle(
            event("private", "text.input", text="Only Alice knows 1234"), audience=A
        )
        if loss == "reused":
            await game.handle(arrival("unbound", "t1"), audience=A)
        elif loss == "lost_confidence":
            await game.handle(event("start", "speech.started", track_id="t1"), audience=A)
            await game.handle(
                event("low", "attention.changed", track_id="t1", confidence=0.1), audience=A
            )
            await game.handle(
                event("high", "attention.changed", track_id="t1", confidence=1), audience=A
            )
        else:
            await game.handle(arrival("unknown", "u"), audience=A)
            await game.handle(event("start", "speech.started", track_id="u"), audience=A)
            await game.handle(event("lost", "presence.left", track_id="u"), audience=A)
            if loss == "rebound":
                await game.handle(arrival("again", "u", participant_id="alice"), audience=A)
                await game.handle(event("old_gone", "presence.left", track_id="t1"), audience=A)
        await game.handle(
            event("words", "speech.final", text="Unknown claim", remember=True), audience=A
        )
        assert "Only Alice knows 1234" not in llm.requests[-1].model_dump_json()
        assert not game.memory.export("game")["memories"]
        assert game.state.last_known_speaker == "alice"


async def test_idle_timer_settles_after_departure():
    clock = Clock()
    game = Runtime(ORACLE, model(), session_id="game", clock=clock)
    await game.handle(arrival())
    await game.handle(event("leave", "presence.left", track_id="t1"))
    stop = asyncio.Event()

    async def advance_clock(seconds):
        clock.advance(seconds)
        if clock() >= 12000:
            stop.set()

    await game.run_timer(stop, interval_s=60, sleep=advance_clock)
    revision = game.state.revision
    assert game.state.affect.model_dump() == pytest.approx(
        game.state.baseline.model_dump(), abs=1e-5
    )
    assert revision < 200
