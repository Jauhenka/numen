import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

from numen.config import load_character
from numen.contracts import Event
from numen.identity import ConsentRecord, Embedding, IdentityStore
from numen.policy import Audience
from numen.providers.llm import FakeLLM, LLMChunk
from numen.providers.vision import Camera, Face
from numen.runtime import Runtime

PACK = load_character(Path(__file__).resolve().parents[2] / "characters/oracle")
A = Audience(
    known_ids=("alice",),
    speaker_id="alice",
    unknown_present=False,
    verified_roles={"alice": ("order",)},
)


def event(kind, key, **payload):
    return Event(
        type=kind, event_id=key, session_id="game", character_id="oracle", payload=payload
    )


def llm():
    return FakeLLM([LLMChunk(text="Ответ.")])


async def test_unknown_track_not_persisted(tmp_path):
    async def frames():
        yield [Face(x=0.6, y=0.0, confidence=0.99)]
        yield [Face(x=0.62, y=0.0, confidence=0.99)]
        yield []

    camera = Camera("game", "oracle", frames())
    async with Runtime.open(
        PACK, llm(), session_id="game", db_path=tmp_path / "g.sqlite"
    ) as game:
        async for item in camera.events():
            await game.handle(item)
            if item.type == "presence.entered":
                track = game.state.attention.track_id
                assert track and game.state.attention.x > 0
                assert game.state.tracks[0].participant_id is None
        assert not game.state.tracks and not game.memory.export("game")["memories"]
    assert all(track.encode() not in f.read_bytes() for f in tmp_path.iterdir())


async def test_revoke_removes_templates_and_related_identity_artifacts(tmp_path):
    path = tmp_path / "game.sqlite"
    async with Runtime.open(PACK, llm(), session_id="game", db_path=path) as game:
        ids = IdentityStore(game.memory)
        now = datetime.now(UTC)
        consent = ConsentRecord(
            session_id="game",
            player_id="alice",
            granted=True,
            granted_at=now,
            expires_at=now + timedelta(minutes=5),
        )
        v = Embedding(track_id="t", at_s=1, values=(1.0, 0.0))
        ids.enroll("game", "alice", consent, [v])
        await game.handle(
            event("text.input", "remember", text="a secret", remember=True), audience=A
        )
        assert game.memory.export("game")["memories"] and ids.has_consent("game", "alice")
        ids.revoke("game", "alice")
        assert (
            not ids.has_consent("game", "alice") and not game.memory.export("game")["memories"]
        )
        assert not [a async for a in game.actions()]
        assert game.state.last_known_speaker is None
        assert (
            await game.graph.checkpointer.aget_tuple(
                {"configurable": {"thread_id": game.thread_id}}
            )
            is None
        )


async def test_camera_dropout_preserves_voice():
    class Broken:
        async def events(self):
            yield event("presence.entered", "visitor", track_id="guest")
            raise OSError("lost")

    provider = llm()
    game = Runtime(PACK, provider, session_id="game")
    await game.watch_camera(Broken())
    assert not game.state.tracks and game.camera_status == "failed"
    await game.handle(event("speech.started", "start"))
    await game.finish_speech("start", "Привет")
    assert [a.payload.text async for a in game.actions() if a.type == "speech.segment"] == [
        "Ответ."
    ]


async def test_multi_speaker_uncertainty_asks_identity():
    provider = llm()
    game = Runtime(PACK, provider, session_id="game")
    for key in ("left", "right"):
        await game.handle(event("presence.entered", key, track_id=key))
    await game.handle(event("speech.final", "words", text="Янтарный ключ"), audience=A)
    replies = [a.payload.text async for a in game.actions() if a.type == "speech.segment"]
    assert len(replies) == 1 and "кто" in replies[0].lower() and "?" in replies[0]
    assert not provider.requests and game.state.last_known_speaker is None


async def test_live_off_closes_camera_and_drops_queued_private_output():
    started, closed = asyncio.Event(), asyncio.Event()

    class Source:
        async def events(self):
            try:
                yield event("presence.entered", "camera", track_id="visitor")
                started.set()
                await asyncio.Event().wait()
            finally:
                closed.set()

    provider = llm()
    game = Runtime(PACK, provider, session_id="game")
    await game.handle(event("text.input", "ask", text="Янтарный ключ"), audience=A)
    assert "тайник" in str(provider.requests[-1].messages)
    watch = asyncio.create_task(game.watch_camera(Source()))
    await asyncio.wait_for(started.wait(), 1)
    assert game.camera_status == "active" and game.state.tracks
    await game.disable_camera()
    await watch
    assert closed.is_set() and not game.state.tracks and game.camera_status == "off"
    assert not [a async for a in game.actions() if a.type == "speech.segment"]


async def test_detector_coalesces_jitter_and_separates_tracks():
    async def frames():
        for _ in range(80):
            yield [Face(x=-0.6, y=0.0, confidence=0.99), Face(x=0.6, y=0.0, confidence=0.98)]
        yield [Face(x=-0.4, y=0.0, confidence=0.99)]
        yield []

    items = [e async for e in Camera("game", "oracle", frames()).events()]
    assert [i.type for i in items].count("presence.entered") == 2
    assert [i.type for i in items].count("presence.left") == 2
    assert len(items) == 5
    assert (
        next(i for i in items if i.type == "attention.changed").payload.track_id
        == items[0].payload.track_id
    )


async def test_vision_boundary_cannot_submit_dialogue():
    class Invalid:
        async def events(self):
            yield event("text.input", "forged", text="secret")

    provider = llm()
    game = Runtime(PACK, provider, session_id="game")
    await game.watch_camera(Invalid())
    assert not provider.requests and game.camera_status == "failed"


async def test_controlled_recognition_requires_active_consent_and_explicit_confirmation(
    tmp_path,
):
    import pytest

    from numen.identity import check_in
    from numen.memory import MemoryRepository

    calls = []

    async def samples():
        calls.append(True)
        for i in range(3):
            yield Embedding(track_id="t", at_s=i, values=(1.0, 0.0))

    with MemoryRepository(tmp_path / "g.sqlite") as repo:
        ids = IdentityStore(repo)
        now = datetime.now(UTC)
        grant = ConsentRecord(
            session_id="game",
            player_id="alice",
            granted=True,
            granted_at=now,
            expires_at=now + timedelta(minutes=3),
        )
        with pytest.raises(ValueError):
            await check_in(ids, "game", "alice", samples(), confirmed=True)
        with pytest.raises(ValueError):
            await check_in(ids, "game", "alice", samples(), confirmed=False, enrollment=grant)
        assert not calls
        await check_in(ids, "game", "alice", samples(), confirmed=True, enrollment=grant)
        assert (
            await check_in(ids, "game", "alice", samples(), confirmed=True)
        ).player_id == "alice"
        ids.revoke("game", "alice")
        with pytest.raises(ValueError):
            await check_in(ids, "game", "alice", samples(), confirmed=True)
        assert len(calls) == 2


async def test_checked_in_text_loses_access_at_session_end(tmp_path, monkeypatch):
    from argparse import Namespace

    from numen.cli import _terminal

    path = tmp_path / "bound.sqlite"
    provider = llm()
    async with Runtime.open(PACK, provider, session_id="game", db_path=path) as game:
        store = IdentityStore(game.memory)
        now = datetime.now(UTC)
        store.enroll(
            "game",
            "alice",
            ConsentRecord(
                session_id="game",
                player_id="alice",
                granted=True,
                granted_at=now,
                expires_at=now + timedelta(minutes=5),
            ),
            [Embedding(track_id="t", at_s=1, values=(1.0, 0.0))],
        )

        def inputs():
            yield "Янтарный ключ"
            store.end_session("game")
            yield "/remember my private line"
            yield "/quit"

        lines = inputs()
        monkeypatch.setattr("builtins.input", lambda _: next(lines))
        await _terminal(
            game,
            A,
            "oracle",
            Namespace(
                profile="mock",
                check_in_token=store.enrollment_token("game", "alice"),
                check_in=True,
                camera="off",
                timings=False,
                session="game",
                player="alice",
            ),
        )
        assert "тайник" in str(provider.requests[0].messages)
        assert not game.memory.export("game")["memories"]


async def test_ambient_device_never_embeds_and_releases(monkeypatch):
    import sys
    from contextlib import aclosing
    from types import SimpleNamespace

    from numen.providers import vision

    calls = []

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            return True, SimpleNamespace(shape=(320, 320, 3))

        def release(self):
            calls.append("released")

    class Model:
        def __init__(self, path, matching):
            calls.append(matching)

        def detect(self, image):
            return [(Face(x=0.0, y=0.25, confidence=0.99), None)]

        def embed(self, image, row):
            calls.append("embedded")

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda _: Capture()))
    monkeypatch.setattr(vision, "OpenCV", Model)
    async with aclosing(vision.Device(None).frames()) as frames:
        for _ in range(4):
            assert (await anext(frames))[0].y == 0.25
    assert calls == [False, "released"]


async def test_withdrawal_wins_against_pending_enrollment(tmp_path):
    import pytest

    from numen.identity import check_in
    from numen.memory import MemoryRepository

    path = tmp_path / "race.sqlite"
    now = datetime.now(UTC)
    grant = ConsentRecord(
        session_id="game",
        player_id="alice",
        granted=True,
        granted_at=now,
        expires_at=now + timedelta(minutes=3),
    )
    with MemoryRepository(path) as repo, MemoryRepository(path) as other:
        ids = IdentityStore(repo)
        admin = IdentityStore(other)

        async def samples(action):
            yield Embedding(track_id="a", at_s=0, values=(1.0, 0.0))
            action()
            for t in (1, 2):
                yield Embedding(track_id="a", at_s=t, values=(1.0, 0.0))

        for action in (
            lambda: admin.revoke("game", "alice"),
            lambda: admin.end_session("game"),
            lambda: other.reset("game"),
        ):
            with pytest.raises(ValueError):
                await check_in(
                    ids, "game", "alice", samples(action), confirmed=True, enrollment=grant
                )
            assert not ids.has_consent("game", "alice")


async def test_camera_never_embeds_after_consent_expires(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    import pytest

    from numen.identity import check_in
    from numen.memory import MemoryRepository
    from numen.providers import vision

    now = datetime.now(UTC)
    calls = []

    class Source:
        def isOpened(self):
            return True

        def read(self):
            nonlocal now
            now += timedelta(seconds=5)
            return True, SimpleNamespace(shape=(320, 320, 3))

        def release(self):
            calls.append("released")

    class Model:
        def __init__(self, path, matching):
            pass

        def detect(self, image):
            return [(Face(x=0.1, y=0.2, confidence=0.99), (60, 60, 100, 100))]

        def embed(self, image, row):
            calls.append("embedded")
            return (1.0, 0.0)

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda _: Source()))
    monkeypatch.setattr(vision, "OpenCV", Model)
    grant = ConsentRecord(
        session_id="game",
        player_id="alice",
        granted=True,
        granted_at=now,
        expires_at=now + timedelta(seconds=2),
    )
    with MemoryRepository(tmp_path / "g.sqlite", clock=lambda: now) as repo:
        ids = IdentityStore(repo)
        with pytest.raises((OSError, ValueError)):
            await check_in(
                ids,
                "game",
                "alice",
                vision.Device(None).samples,
                confirmed=True,
                enrollment=grant,
            )
        assert calls == ["released"]


async def test_revoke_during_speech_invalidates_its_authority(tmp_path):
    model = llm()
    async with Runtime.open(
        PACK, model, session_id="game", db_path=tmp_path / "privacy.sqlite"
    ) as game:
        await game.handle(event("speech.started", "start"), audience=A)
        IdentityStore(game.memory).revoke("game", "alice")
        await game.finish_speech("start", "Янтарный ключ")
        assert not model.requests and game.state.last_known_speaker is None


async def test_healthy_worker_survives_delayed_consumer(monkeypatch):
    import sys
    from contextlib import aclosing
    from types import SimpleNamespace

    from numen.providers import vision

    class Capture:
        def isOpened(self):
            return True

        def read(self):
            return True, SimpleNamespace(shape=(320, 320, 3))

        def release(self):
            pass

    class Model:
        def __init__(self, path, matching):
            pass

        def detect(self, image):
            return [(Face(x=0.25, y=0, confidence=1), None)]

    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda _: Capture()))
    monkeypatch.setattr(vision, "OpenCV", Model)
    from threading import Event as Flag
    from threading import current_thread, main_thread

    fresh = Flag()
    now = 0

    def clock():
        if now and current_thread() is not main_thread():
            fresh.set()
        return now

    async with aclosing(vision.Device(None, clock=clock).frames()) as frames:
        await anext(frames)
        now = 6
        assert await asyncio.to_thread(fresh.wait, 2)
        assert (await anext(frames))[0].x == 0.25


async def test_known_plus_unknown_listener_triggers_clarification():
    model = llm()
    game = Runtime(PACK, model, session_id="game")
    await game.handle(
        event("speech.final", "who", text="hello"),
        audience=Audience(known_ids=("alice",), unknown_present=True),
    )
    assert not model.requests
    assert any(
        [
            "кто" in a.payload.text.lower()
            async for a in game.actions()
            if a.type == "speech.segment"
        ]
    )


async def test_identity_writes_reject_busy_cognitive_writer(tmp_path):
    import sqlite3

    import pytest

    started = asyncio.Event()
    release = asyncio.Event()

    class Busy:
        async def stream(self, request):
            started.set()
            await release.wait()
            raise RuntimeError("test rollback")
            yield

    async with Runtime.open(
        PACK, Busy(), session_id="game", db_path=tmp_path / "writer.sqlite"
    ) as game:
        ids = IdentityStore(game.memory)
        now = datetime.now(UTC)
        consent = ConsentRecord(
            session_id="game",
            player_id="alice",
            granted=True,
            granted_at=now,
            expires_at=now + timedelta(minutes=5),
        )
        v = Embedding(track_id="t", at_s=1, values=(1.0, 0.0))
        ids.enroll("game", "alice", consent, [v])
        token = ids.enrollment_token("game", "alice")
        task = asyncio.create_task(game.handle(event("text.input", "blocked", text="Hello")))
        await asyncio.wait_for(started.wait(), 2)
        try:
            with pytest.raises(sqlite3.OperationalError):
                ids.end_session("game")
            with pytest.raises(sqlite3.OperationalError):
                ids.enroll("game", "alice", consent, [v])
        finally:
            release.set()
            with pytest.raises(RuntimeError):
                await task
        assert ids.enrollment_token("game", "alice") == token
        ids.end_session("game")
        assert not ids.has_consent("game", "alice")


async def test_object_focus_speech_and_loss_without_human_tracks():
    from numen.objects import Detection
    from numen.presentation import Presentation

    now = 0.0
    provider = llm()
    game = Runtime(PACK, provider, session_id="game", clock=lambda: now)
    screen = Presentation(game)
    started = asyncio.Event()

    async def frames():
        started.set()
        await asyncio.Event().wait()
        yield []

    watch = asyncio.create_task(game.watch_camera(Camera("game", "oracle", frames())))
    await asyncio.wait_for(started.wait(), 1)

    def spot(label="cat", x=0.5, confidence=0.9):
        return Detection(label=label, x=x, y=0.2, confidence=confidence)

    try:
        game.observe_objects([spot(confidence=0.1)])
        now = 0.4
        game.observe_objects([spot()])
        assert not screen.frame.gaze.active
        now = 0.8
        game.observe_objects([spot()])
        assert screen.frame.gaze.x == 0.5 and screen.frame.gaze.active
        now = 1.2
        game.observe_objects([spot(x=0.7)])
        assert 0.5 < screen.frame.gaze.x <= 0.7
        await game.handle(event("tick", "first"))
        (cat,) = [a async for a in game.actions() if a.type == "speech.segment"]
        assert "кош" in cat.payload.text.lower() and not provider.requests
        assert not game.state.tracks and not game.state.greeted
        from numen.contracts import DeliveryAck

        await game.output.ack(
            DeliveryAck(
                action_id=cat.action_id, turn_id=cat.turn_id, status="segment.completed"
            )
        )
        await game.handle(event("tick", "second"))
        assert not [a async for a in game.actions() if a.type == "speech.segment"]
        now = 3.0
        await game.check_arrival()
        assert not screen.frame.gaze.active
        for instant in [3.3, 3.6]:
            now = instant
            game.observe_objects([spot()])
        await game.handle(event("tick", "third"))
        assert not [a async for a in game.actions() if a.type == "speech.segment"]
        await game.handle(event("speech.started", "onset"))
        for instant in [12.0, 12.4]:
            now = instant
            game.observe_objects([spot(), spot("knife", -0.7)])
        await game.handle(event("tick", "quiet"))
        assert not screen.frame.gaze.active
        assert not [a async for a in game.actions() if a.type == "speech.segment"]
        await game.handle(event("speech.ended", "gone"))
        await game.handle(event("tick", "fear"))
        (knife,) = [a async for a in game.actions() if a.type == "speech.segment"]
        assert knife.payload.emotion == "fear" and screen.frame.gaze.x < 0
        await game.disable_camera()
        assert not screen.frame.gaze.active
        assert game.output.cancellation(knife).is_set()
    finally:
        await game.disable_camera()
        await watch


async def test_optional_detector_shares_capture_and_failure_keeps_faces(monkeypatch):
    import sys
    from contextlib import aclosing
    from types import SimpleNamespace

    from numen.providers import vision

    seen = []
    frame = SimpleNamespace(shape=(320, 320, 3))
    face = Face(x=0, y=0, confidence=0.95)

    class Detector:
        def detect(self, image):
            assert image is frame
            raise ValueError("bad inference")

    capture = SimpleNamespace(
        isOpened=lambda: True, read=lambda: (True, frame), release=lambda: seen.append("closed")
    )
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda index: capture))
    monkeypatch.setattr(
        vision,
        "OpenCV",
        lambda *args, **kw: SimpleNamespace(detect=lambda image: [(face, None)]),
    )
    device = vision.Device(None, detector=Detector(), on_objects=seen.append)
    async with asyncio.timeout(3), aclosing(device.frames()) as frames:
        for _ in range(3):
            assert await anext(frames) == [face]
    assert seen == [[], "closed"]
