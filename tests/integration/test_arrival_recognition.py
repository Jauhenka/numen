"""Synthetic consent, recognition and public-only arrival behavior."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from numen.config import load_character
from numen.contracts import Event
from numen.identity import ArrivalMatcher, ConsentRecord, Embedding, IdentityStore
from numen.memory import MemoryRepository
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime

NOW = datetime(2026, 1, 1, tzinfo=UTC)
PACK = load_character(Path(__file__).resolve().parents[2] / "characters/oracle")


@pytest.fixture
def store(tmp_path):
    with MemoryRepository(tmp_path / "game.sqlite", clock=lambda: NOW) as repo:
        yield IdentityStore(repo)


def sample(t, xy=(1.0, 0.0), track="solo"):
    return Embedding(track_id=track, at_s=t, values=xy)


def enroll(store, player="p1", name="Луна", xy=(1.0, 0.0)):
    consent = ConsentRecord(
        session_id="winter",
        player_id=player,
        granted=True,
        granted_at=NOW,
        expires_at=NOW + timedelta(minutes=10),
        arrival_name=name,
    )
    store.enroll("winter", player, consent, [sample(0, xy)])


def test_checkin_grant_never_authorizes_automatic_recognition(store):
    enroll(store, name=None)
    with pytest.raises(ValueError, match="enroll"):
        ArrivalMatcher(store, "winter", confirmed=True)
    enroll(store)
    with pytest.raises(ValueError, match="confirm"):
        ArrivalMatcher(store, "winter", confirmed=False)
    with pytest.raises(ValueError, match="enroll"):
        ArrivalMatcher(store, "another", confirmed=True)
    with pytest.raises(ValueError):
        enroll(store, name="<order>")
    enroll(store, "p2", None, (0.0, 1.0))
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)
    for t in [0, 0.5, 1]:
        arrivals.observe(sample(t, (0.0, 1.0)))
    assert arrivals.name(1) is None


def test_stable_solo_vote_resets_on_unknown_lost_track_and_stale_sample(store):
    enroll(store)
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)
    arrivals.observe(sample(0))
    assert arrivals.name(0) is None
    arrivals.observe(sample(0.5, track="b"))
    assert arrivals.name(0.5) is None
    arrivals.observe(sample(1, track="b"))
    assert arrivals.name(1) == "Луна"
    arrivals.observe(sample(1.5, (0.0, 1.0), "b"))
    assert arrivals.name(1.5) is None
    arrivals.observe(sample(2))
    arrivals.reset()
    arrivals.observe(sample(2.5))
    assert arrivals.name(2.5) is None
    arrivals.observe(sample(3))
    assert arrivals.name(3) == "Луна" and arrivals.name(6) is None


@pytest.mark.parametrize("change", ["expire", "revoke", "replace", "end", "reset"])
def test_roster_change_disarms_even_inflight_matching(store, change):
    enroll(store)
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)
    arrivals.observe(sample(0))
    assert arrivals.permitted()
    if change == "expire":
        store.repository.clock = lambda: NOW + timedelta(minutes=10)
    elif change == "revoke":
        store.revoke("winter", "p1")
    elif change == "replace":
        enroll(store)
    elif change == "end":
        store.end_session("winter")
    else:
        store.repository.reset("winter")
    arrivals.observe(sample(0.5))
    assert not arrivals.permitted()
    assert arrivals.name(0.5) is None


def test_ambiguous_live_votes_never_choose_a_name(store):
    enroll(store)
    enroll(store, "p2", "Мира", (1.0, 0.05))
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)
    for t in [0, 0.5, 1]:
        arrivals.observe(sample(t))
        assert arrivals.name(t) is None


async def test_live_device_only_embeds_one_suitable_consented_face(store, monkeypatch):
    import sys
    from contextlib import aclosing
    from types import SimpleNamespace

    from numen.providers import vision

    enroll(store)
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)
    counts = []
    n = 2

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            return True, SimpleNamespace(shape=(320, 320, 3))

        def release(self):
            counts.append("released")

    class Model:
        def __init__(self, path, matching):
            assert matching

        def detect(self, image):
            return [(vision.Face(x=0, y=0, confidence=0.99), (10, 10, 120, 120))] * n

        def embed(self, image, row):
            counts.append("embedded")
            return (1.0, 0.0)

    monkeypatch.setattr(vision, "OpenCV", Model)
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda _: Capture()))
    async with (
        asyncio.timeout(4),
        aclosing(vision.Device(None).frames(arrivals=arrivals)) as stream,
    ):
        for _ in range(5):
            assert len(await anext(stream)) == 2
        assert counts == []
        n = 1
        while not arrivals.name(asyncio.get_running_loop().time()):
            await anext(stream)
        assert counts == ["embedded", "embedded"]
        n = 2
        while len(await anext(stream)) != 2:
            pass
        assert arrivals.name(asyncio.get_running_loop().time()) is None
        store.revoke("winter", "p1")
        n = 1
        for _ in range(12):
            await anext(stream)
    assert counts == ["embedded", "embedded", "released"]


@pytest.mark.parametrize("loss", ["normal", "withdraw", "crowd", "dropout", "stale"])
async def test_named_greeting_is_public_only_and_cancellable(store, loss):
    enroll(store)
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)
    now = 0.0
    model = FakeLLM([LLMChunk(text="Public reply.")])
    game = Runtime(PACK, model, session_id="winter", memory=store.repository, clock=lambda: now)

    def event(key, kind, **payload):
        return Event(
            event_id=key, type=kind, session_id="winter", character_id="oracle", payload=payload
        )

    seen = asyncio.Event()

    class Provider:
        async def events(self):
            yield event("enter", "presence.entered", track_id="visitor")
            seen.set()
            await asyncio.Event().wait()

    watch = asyncio.create_task(game.watch_camera(Provider(), arrivals=arrivals))
    try:
        await asyncio.wait_for(seen.wait(), 1)
        arrivals.observe(sample(1.5))
        arrivals.observe(sample(2))
        now = 2.1
        await game.handle(event("tick", "tick"))
        if loss == "withdraw":
            store.revoke("winter", "p1")
        if loss == "stale":
            now += 2
        if loss == "dropout":
            await game.disable_camera()
        if loss == "crowd":
            await game.handle(event("enter2", "presence.entered", track_id="second"))
        lines = [a async for a in game.actions() if a.type == "speech.segment"]
        if loss != "normal":
            assert not lines
            return
        assert len(lines) == 1 and "Луна" in lines[0].payload.text
        assert not model.requests
        assert game.state.last_known_speaker is None
        assert game.state.tracks[0].participant_id is None
        assert "Луна" not in str(store.repository.export("winter"))
        revoked = game.output.cancellation(lines[0])
        arrivals.reset()
        await game.check_arrival()
        assert revoked.is_set()
        await game.handle(event("voice", "speech.final", text="Янтарный ключ"))
        assert len(model.requests) == 1
        assert "тайник" not in str(model.requests[0].messages)
        assert "Луна" not in str(model.requests[0].messages)
    finally:
        await game.disable_camera()
        await watch


def test_live_cli_requires_controlled_area_and_database(tmp_path, monkeypatch, capsys):
    import sys

    from numen.cli import main

    args = ["numen", "run", "--character", "characters/oracle", "--recognize-arrivals"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        main()
    assert "--camera on" in capsys.readouterr().err
    args.extend(["--camera", "on", "--db", str(tmp_path / "game.sqlite")])
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2
    assert "interactive" in capsys.readouterr().err


def test_enrollment_explains_public_name_and_requires_participant(
    tmp_path, monkeypatch, capsys
):
    import sys

    from numen.cli import main
    from numen.vision_cli import Device

    db = tmp_path / "game.sqlite"
    args = [
        "numen",
        "identity",
        "enroll",
        "--db",
        str(db),
        "--session",
        "winter",
        "--player",
        "p1",
        "--arrival-name",
        "Луна",
    ]
    calls = []

    async def samples(self, authorize):
        authorize()
        calls.append("capture")
        for t in (1, 2, 3):
            yield sample(t)

    monkeypatch.setattr(Device, "samples", samples)
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    assert main() == 2 and not calls
    message = capsys.readouterr().err
    assert "Луна" in message and "automatic" in message and "public" in message
    monkeypatch.setattr("builtins.input", lambda _: "I CONSENT")
    assert main() == 0 and calls == ["capture"]
    with MemoryRepository(db) as repo:
        assert ArrivalMatcher(IdentityStore(repo), "winter", confirmed=True).permitted()


async def test_operator_confirmation_precedes_live_device(store, monkeypatch, capsys):
    import sys
    from types import SimpleNamespace

    from numen.vision_cli import Device, camera_session

    enroll(store)
    game = Runtime(PACK, FakeLLM([]), session_id="winter", memory=store.repository)
    folder = store.path.parent
    (folder / "face_detection_yunet_2023mar.onnx").touch()
    (folder / "face_recognition_sface_2021dec.onnx").touch()
    args = SimpleNamespace(
        camera="on", recognize_arrivals=True, session="winter", vision_models=folder
    )
    started = asyncio.Event()

    async def frames(self, *, arrivals):
        assert arrivals.permitted()
        started.set()
        await asyncio.Event().wait()
        yield []

    monkeypatch.setattr(Device, "frames", frames)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _: "no")
    with pytest.raises(ValueError, match="declined"):
        async with camera_session(game, args):
            pass
    assert not started.is_set()
    monkeypatch.setattr("builtins.input", lambda _: "ALL OPTED IN")
    async with camera_session(game, args):
        await asyncio.wait_for(started.wait(), 1)
        assert "recognition ON" in capsys.readouterr().err
    assert game.camera_status == "off"


def test_legacy_checkin_migration_does_not_expand_consent(tmp_path):
    import json
    import sqlite3

    repo = MemoryRepository(tmp_path / "game.sqlite", clock=lambda: NOW)
    with repo:
        repo.identity_path.touch(mode=0o600)
        db = sqlite3.connect(repo.identity_path)
        with db:
            db.execute(
                "CREATE TABLE enrollments(session TEXT,player TEXT,token TEXT,granted REAL,expires REAL,templates BLOB NOT NULL,PRIMARY KEY(session,player))"
            )
            db.execute(
                "INSERT INTO enrollments VALUES(?,?,?,?,?,?)",
                (
                    "winter",
                    "p1",
                    "a",
                    NOW.timestamp(),
                    NOW.timestamp() + 60,
                    json.dumps([[1.0, 0.0]]),
                ),
            )
        db.close()
        store = IdentityStore(repo)
        assert store.has_consent("winter", "p1")
        with pytest.raises(ValueError, match="enroll"):
            ArrivalMatcher(store, "winter", confirmed=True)


async def test_matcher_cannot_cross_same_named_games_in_different_databases(store, tmp_path):
    enroll(store)
    arrivals = ArrivalMatcher(store, "winter", confirmed=True)

    class Provider:
        def events(self):
            raise AssertionError("camera opened outside the game")

    with MemoryRepository(tmp_path / "different.sqlite") as repo:
        game = Runtime(PACK, FakeLLM([]), session_id="winter", memory=repo)
        with pytest.raises(ValueError, match="scope"):
            await game.watch_camera(Provider(), arrivals=arrivals)


def test_live_operator_sees_matching_and_loss_of_consent(store):
    enroll(store)
    notices = []
    arrivals = ArrivalMatcher(store, "winter", confirmed=True, notify=notices.append)
    arrivals.observe(sample(0))
    arrivals.observe(sample(0.5))
    assert "matched" in notices[-1] and "Луна" not in notices[-1]
    store.revoke("winter", "p1")
    assert not arrivals.permitted()
    assert "recognition OFF" in notices[-1]


@pytest.mark.parametrize("template", ["No name.", "{name} " * 60])
def test_pack_greeting_has_one_bounded_substitution(template):
    from numen.config import Persona

    with pytest.raises(ValueError):
        Persona.model_validate(PACK.persona.model_dump() | {"return_greeting": template})
