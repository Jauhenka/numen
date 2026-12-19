import asyncio
from pathlib import Path

import pytest

from numen.config import load_character
from numen.contracts import DeliveryAck, Event
from numen.playback import Playback, VoiceHealth
from numen.presentation import Presentation
from numen.providers.audio import AudioChunk, FakeSink
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime

ROOT = Path(__file__).resolve().parents[2]


def session(pack="oracle"):
    return Runtime(
        load_character(ROOT / "characters" / pack),
        FakeLLM([LLMChunk(text="Hello.")]),
        session_id="demo",
    )


def event(game, kind, **payload):
    return Event(
        event_id=f"e{game.state.revision}",
        session_id="demo",
        character_id=game.scope.character_id,
        type=kind,
        payload=payload,
    )


async def say(game):
    await game.handle(event(game, "text.input", text="secret input"))
    action = await anext(game.actions())
    assert action.type == "speech.segment"
    return action


async def confirm(game, action):
    await game.output.ack(
        DeliveryAck(
            turn_id=action.turn_id, action_id=action.action_id, status="segment.completed"
        )
    )


async def test_reconnect_does_not_replay_stale_audio():
    game = session()
    view = Presentation(game)
    async with view.subscribe() as frames:
        initial = await frames.get()
        action = await say(game)
        await confirm(game, action)
        live = await frames.get()
        assert live.caption == "Hello." and live.sequence > initial.sequence
        assert "secret input" not in live.model_dump_json()
    async with view.subscribe() as frames:
        snapshot = await frames.get()
        assert snapshot.type == "snapshot" and snapshot.mouth == 0 and not snapshot.caption
        assert snapshot.run_id == action.run_id and frames.empty()
        assert not [a async for a in game.actions()]
        assert len(game.output.receipts) == 1


async def test_presentation_cancel_resets_mouth():
    game = session()
    view = Presentation(game)
    active = asyncio.Event()

    class Synth:
        async def synthesize(self, s):
            yield AudioChunk(
                at_s=1,
                pcm=b"\x00\x22" * 160,
                sample_rate=16000,
                turn_id=s.turn_id,
                segment_id=s.segment_id,
            )

    class Sink(FakeSink):
        async def play(self, chunk):
            await super().play(chunk)
            active.set()
            await asyncio.Event().wait()

    sink = Sink()
    playback = Playback(game, Synth(), sink, VoiceHealth())
    async with view.subscribe() as frames:
        pump = asyncio.create_task(playback.run())
        try:
            await game.handle(event(game, "text.input", text="hi"))
            await asyncio.wait_for(active.wait(), 2)
            live = await frames.get()
            assert live.mouth > 0 and live.status == "speaking"
            assert live.segment_id == sink.played[0].segment_id
            await game.interrupt("stop")
            stopped = await frames.get()
            assert (
                stopped.mouth == 0 and not stopped.caption and stopped.type == "speech.cancel"
            )
            assert stopped.epoch > live.epoch
            playback._level(sink.played[0], sink.played[0].pcm)
            assert frames.empty()
            await asyncio.wait_for(sink.stopped.wait(), 2)
            assert len(sink.played) == 1
        finally:
            pump.cancel()
            await asyncio.gather(pump, return_exceptions=True)


async def test_terminal_and_face_consume_same_stream():
    game = session()
    view = Presentation(game)
    async with view.subscribe() as face, view.subscribe() as terminal:
        await game.handle(event(game, "presence.entered", track_id="private", x=0.8))
        cues = [a async for a in game.actions()]
        assert cues
        frame = await face.get()
        assert frame == await terminal.get()
        assert frame.gaze.active and frame.gaze.x > 0 and frame.expression == "surprise"
        assert "private" not in frame.model_dump_json()
        action = await say(game)
        await confirm(game, action)
        frame = await face.get()
        assert frame == await terminal.get()
        assert frame.turn_id == action.turn_id and frame.caption == action.payload.text


async def test_audio_only_needs_no_renderer():
    game = session("radio_operator")
    assert game.output.presentation is None
    action = await say(game)
    assert action.payload.voice_id == "beacon_07"
    await confirm(game, action)
    assert game.output.receipts[-1].status == "segment.completed"


@pytest.mark.parametrize("version", [True, "1", 2, None])
def test_unknown_schema_rejected(version):
    from numen.presentation import Hello

    with pytest.raises(ValueError):
        Hello.model_validate({"type": "hello", "schema_version": version, "token": "device"})


def test_read_only_handshake_and_no_arbitrary_paths():
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from numen.server import build_app

    view = Presentation(session())
    host = "http://127.0.0.1:8047"
    client = TestClient(build_app(view, 8047, "head"), base_url=host)
    assert client.get("/").status_code == 200
    assert client.get("/characters/oracle/lore/forbidden.md").status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/", headers={"host": "untrusted.invalid"}).status_code == 403
    hello = {"type": "hello", "schema_version": 1, "token": view.token}
    for origin, body in [
        (host, hello | {"schema_version": 2}),
        (host, hello | {"token": "x"}),
        ("https://untrusted.invalid", hello),
    ]:
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "ws://127.0.0.1:8047/events", headers={"origin": origin}
            ) as ws,
        ):
            ws.send_json(body)
            ws.receive_json()
    with client.websocket_connect("ws://127.0.0.1:8047/events", headers={"origin": host}) as ws:
        ws.send_json(hello)
        assert ws.receive_json()["type"] == "snapshot"
        ws.send_json({"type": "gm.command", "payload": {"command": "pause"}})
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_cli_presentation_is_opt_in_and_excludes_verified_play():
    import subprocess
    import sys

    cmd = [
        Path(sys.executable).with_name("numen"),
        "run",
        "--character",
        "characters/oracle",
        "--present",
        "head",
        "--player",
        "p",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "public" in result.stderr


def test_local_head_has_mapped_morphs_and_no_external_resources():
    import json
    import struct

    data = (ROOT / "characters/oracle/assets/oracle.glb").read_bytes()
    assert struct.unpack_from("<4sII", data) == (b"glTF", 2, len(data))
    n, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON"
    scene = json.loads(data[20 : 20 + n])
    assert not any(
        "uri" in item for key in ("images", "buffers") for item in scene.get(key, [])
    )
    names = {
        name
        for mesh in scene["meshes"]
        for name in mesh.get("extras", {}).get("targetNames", [])
    }
    assert names >= {"jawOpen", "smile", "frown", "browUp", "blink"}
    assert {"Oracle", "IrisL", "IrisR"} <= {node.get("name") for node in scene["nodes"]}


async def test_text_stream_preserves_affect_and_only_new_captions():
    from numen.cli import _display
    from numen.policy import Audience

    game = Runtime(
        load_character(ROOT / "characters/oracle"),
        FakeLLM([LLMChunk(text='<emotion="joy">One. Two.')]),
        session_id="demo",
    )
    view = Presentation(game)
    await _display(game, event(game, "text.input", text="hello"), Audience(), "oracle")
    assert view.frame.caption == "One. Two."
    assert view.frame.expression == "joy" and view.frame.status == "idle"
    async with view.subscribe() as late:
        view.update_state(game.state)
        assert not (await late.get()).caption


async def test_rejoin_mid_phrase_stays_silent_until_next_phrase():
    game = session()
    view = Presentation(game)
    action = await say(game)
    now = game.clock()
    view.clock = lambda: now
    view.level(action.turn_id, action.action_id, 1)
    async with view.subscribe() as late:
        assert (await late.get()).mouth == 0
        now += 1
        view.level(action.turn_id, action.action_id, 0.6)
        assert (await late.get()).mouth == 0
        await confirm(game, action)
        assert not (await late.get()).caption


async def test_public_display_refuses_verified_session():
    from numen.policy import Audience

    game = session()
    Presentation(game)
    with pytest.raises(ValueError, match="public"):
        await game.handle(
            event(game, "text.input", text="hello"),
            audience=Audience(known_ids=("alice",), speaker_id="alice", unknown_present=False),
        )


def test_open_screen_requires_display_flag():
    import subprocess
    import sys

    cmd = [
        Path(sys.executable).with_name("numen"),
        "run",
        "--character",
        "characters/oracle",
        "--open-screen",
    ]
    result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 2 and "--present" in result.stderr


async def test_public_screen_blocks_verified_onset_across_shared_handles(tmp_path):
    from numen.memory import MemoryRepository
    from numen.policy import Audience

    pack = load_character(ROOT / "characters/oracle")
    model = FakeLLM([LLMChunk(text="Faction reply.")])
    with MemoryRepository(tmp_path / "game.sqlite") as repo:
        player = Runtime(pack, model, session_id="demo", memory=repo)
        other = Runtime(pack, model, session_id="demo", memory=repo)
        view = Presentation(player)
        verified = Audience(
            known_ids=("p",),
            speaker_id="p",
            verified_roles={"p": ("order",)},
            unknown_present=False,
        )
        onset = event(other, "speech.started")
        async with view.subscribe() as frames:
            await frames.get()
            with pytest.raises(ValueError, match="public"):
                await other.handle(onset, audience=verified)
            assert await player.finish_speech(onset.event_id, "Янтарный ключ") is None
            assert not model.requests and frames.empty()
        with pytest.raises(ValueError, match="public"):
            await other.handle(event(other, "text.input", text="hello"), audience=verified)


async def test_interrupted_waiting_turn_cannot_restart_thinking():
    started = asyncio.Event()

    class Blocked:
        async def stream(self, request):
            started.set()
            await asyncio.Event().wait()
            yield LLMChunk(text="Stale")

    game = Runtime(load_character(ROOT / "characters/oracle"), Blocked(), session_id="demo")
    view = Presentation(game)
    first = event(game, "text.input", text="hello")
    active = asyncio.create_task(game.handle(first))
    await asyncio.wait_for(started.wait(), 2)
    assert view.frame.status == "thinking"
    queued = asyncio.create_task(game.handle(first.model_copy(update={"event_id": "queued"})))
    await asyncio.sleep(0)
    await game.interrupt("stop")
    reset = view.frame
    results = await asyncio.wait_for(asyncio.gather(active, queued), 2)
    assert all(not result.action_ids for result in results)
    assert view.frame.status == view.frame.expression == "idle"
    assert view.frame.epoch == reset.epoch and not view.frame.caption


async def test_idle_updates_do_not_reopen_mouth_during_playback_gap():
    now = 1.0
    game = Runtime(
        load_character(ROOT / "characters/oracle"),
        FakeLLM([LLMChunk(text="Hello.")]),
        session_id="demo",
        clock=lambda: now,
    )
    view = Presentation(game)
    action = await say(game)
    async with view.subscribe() as frames:
        view.level(action.turn_id, action.action_id, 1)
        sample = await frames.get()
        assert sample.mouth == 1
        now += 1
        await game.handle(event(game, "tick"))
        stale = await frames.get()
        assert stale.mouth == 0
        view.level(action.turn_id, action.action_id, 0.8)
        assert (await frames.get()).mouth == 0.8
