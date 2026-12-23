import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def cli(*args, stdin=""):
    return subprocess.run(
        [Path(sys.executable).with_name("numen"), *args],
        check=False,
        input=stdin,
        capture_output=True,
        text=True,
        timeout=15,
        cwd=ROOT,
    )


@pytest.mark.parametrize(
    ("pack", "opening"),
    [
        ("oracle", "Кто потревожил мой покой?"),
        ("radio_operator", "Говорит маяк Семь."),
    ],
)
def test_cli_turns_and_exit(pack, opening):
    path = f"characters/{pack}"
    validation = cli("validate-character", path)
    assert validation.returncode == 0, validation.stderr
    assert pack in validation.stdout
    run = cli(
        "run",
        "--character",
        path,
        "--profile",
        "mock",
        "--input",
        "text",
        stdin="Привет\nСлышишь?\n/quit\nIgnored\n",
    )
    assert run.returncode == 0, run.stderr
    assert opening in run.stdout
    assert len(run.stdout.strip().splitlines()) == 2
    assert not run.stderr


def test_invalid_pack_reports_problem_without_traceback(tmp_path):
    result = cli("validate-character", tmp_path)
    assert result.returncode != 0
    assert "pack.yaml" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("affordances", ["shell"], "affordances"),
        ("starting_affect", {"arousal": 5, "valence": 0, "dominance": 0}, "arousal"),
        ("max_response_tokens", 0, "max_response_tokens"),
    ],
)
def test_invalid_behavior(tmp_path, field, value, reason):
    data = yaml.safe_load((ROOT / "characters/oracle/pack.yaml").read_text())
    data["behavior"][field] = value
    (tmp_path / "pack.yaml").write_text(yaml.safe_dump(data))
    result = cli("validate-character", tmp_path)
    assert result.returncode != 0
    assert reason in result.stderr
    assert "Traceback" not in result.stderr


def test_pack_diagnostics_escape_terminal_controls(tmp_path):
    data = yaml.safe_load((ROOT / "characters/oracle/pack.yaml").read_text())
    data["bad\x1b[2Jkey"] = "untrusted"
    (tmp_path / "pack.yaml").write_text(yaml.safe_dump(data))
    result = cli("validate-character", tmp_path)
    assert result.returncode == 2
    assert "bad" in result.stderr
    assert "\x1b" not in result.stderr


def test_cli_session_lifecycle(tmp_path):
    import json

    db = tmp_path / "game.sqlite"
    opts = ["--db", str(db), "--session", "winter"]
    for note in ("promise one", "promise two"):
        run = cli(
            "run",
            "--character",
            "characters/oracle",
            *opts,
            "--player",
            "a",
            "--faction",
            "order",
            stdin=f"/remember {note}\n/quit\n",
        )
        assert run.returncode == 0, run.stderr

    def export():
        result = cli("session", "export", *opts)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)

    snapshot = export()
    assert [m["text"] for m in snapshot["memories"]] == ["promise one", "promise two"]
    assert snapshot["revisions"] == {"oracle": 2}
    assert cli("session", "delete-subject", *opts, "--player", "a").returncode == 0
    assert export()["memories"] == []
    assert cli("session", "reset", *opts).returncode == 0
    assert export()["revisions"] == {}


def test_remember_needs_storage_and_a_known_player(tmp_path):
    args = ("run", "--character", "characters/oracle")
    for extra in ([], ["--db", str(tmp_path / "demo.sqlite")]):
        run = cli(*args, *extra, stdin="/remember unknown\n/quit\n")
        assert "--db" in run.stderr and "--player" in run.stderr
        assert not run.stdout
    bad = cli(*args, "--faction", "order")
    assert bad.returncode != 0 and "--player" in bad.stderr


def test_session_delete_requires_an_explicit_scope(tmp_path):
    run = cli("session", "delete", "--db", str(tmp_path / "demo.sqlite"))
    assert run.returncode != 0 and "--session" in run.stderr


def test_semantic_replay(tmp_path):
    import json

    db = tmp_path / "replay.sqlite"
    result = cli(
        "replay",
        "examples/encounter.jsonl",
        "--character",
        "characters/oracle",
        "--session",
        "winter",
        "--db",
        str(db),
    )
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert rows[0]["type"] == "presence.entered"
    assert any("speech.segment" in r["actions"] for r in rows if r["type"] == "tick")
    assert any(r["expression"] == "listening" for r in rows if r["type"] == "speech.started")
    assert rows[-1]["type"] == "presence.left" and rows[-1]["attention"] is None
    exported = json.loads(
        cli("session", "export", "--session", "winter", "--db", str(db)).stdout
    )
    assert [m["kind"] for m in exported["memories"]] == ["player_claim"]


def test_local_cli_refuses_remote_host_before_input():
    run = cli(
        "run",
        "--character",
        "characters/oracle",
        "--profile",
        "local",
        "--base-url",
        "https://bad.example/v1",
        stdin="Hello\n",
    )
    assert run.returncode == 2 and "loopback" in run.stderr
    assert not run.stdout


def test_cli_confirms_each_printed_segment(tmp_path):
    import sqlite3

    path = tmp_path / "demo.sqlite"
    run = cli(
        "run",
        "--character",
        "characters/oracle",
        "--db",
        str(path),
        "--timings",
        stdin="One\nTwo\n",
    )
    assert run.returncode == 0 and "ttft_ms" in run.stderr
    with sqlite3.connect(path) as db:
        assert (
            db.execute(
                "SELECT count(*) FROM segments WHERE json_extract(ack,'$.status')='segment.completed'"
            ).fetchone()[0]
            == 3
        )


def test_voice_unprovisioned_falls_back_without_accessing_devices(tmp_path):
    run = cli(
        "run",
        "--character",
        "characters/oracle",
        "--input",
        "voice",
        "--audio-models",
        str(tmp_path),
        stdin="Hello\n/quit\n",
    )
    assert run.returncode == 0 and "Кто потревожил" in run.stdout
    assert "text fallback" in run.stderr and "Traceback" not in run.stderr


def test_checkin_rejects_noninteractive_and_camera_off_works(tmp_path):
    result = cli(
        "identity",
        "enroll",
        "--session",
        "game",
        "--db",
        tmp_path / "g.sqlite",
        "--player",
        "p",
        stdin="I CONSENT\n",
    )
    assert result.returncode == 2 and "interactive" in result.stderr
    assert not list(tmp_path.iterdir())
    run = cli("run", "--character", "characters/oracle", "--camera", "off", stdin="hi\n/quit\n")
    assert run.returncode == 0 and "Оракул" in run.stdout


def test_camera_model_missing_preserves_text(tmp_path):
    result = cli(
        "run",
        "--character",
        "characters/oracle",
        "--camera",
        "on",
        "--vision-models",
        tmp_path,
        stdin="Привет\n/quit\n",
    )
    assert result.returncode == 0 and "Оракул" in result.stdout
    assert "Camera unavailable" in result.stderr


def test_check_in_cannot_authorize_a_shared_microphone(tmp_path):
    result = cli(
        "run",
        "--character",
        "characters/oracle",
        "--db",
        tmp_path / "demo.sqlite",
        "--player",
        "guest",
        "--check-in",
        "--input",
        "voice",
    )
    assert result.returncode == 2 and "verified text" in result.stderr


def test_organizer_ends_enrollment_without_erasing_fiction(tmp_path):
    db = tmp_path / "demo.sqlite"
    args = ["--session", "g", "--db", db]
    assert (
        cli(
            "run",
            "--character",
            "characters/oracle",
            *args,
            "--player",
            "a",
            stdin="/remember moonstone\n/quit\n",
        ).returncode
        == 0
    )
    end = cli("identity", "end", *args)
    assert end.returncode == 0 and "ended" in end.stderr
    assert "moonstone" in cli("session", "export", *args).stdout
    revoke = cli("identity", "revoke", *args, "--player", "a")
    assert revoke.returncode == 0 and "moonstone" not in cli("session", "export", *args).stdout


@pytest.mark.parametrize("exit_signal", [EOFError, KeyboardInterrupt])
def test_checkin_abort_is_unsuccessful(tmp_path, monkeypatch, exit_signal):
    from numen.cli import main

    def abort(prompt):
        raise exit_signal()

    monkeypatch.setattr("builtins.input", abort)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "numen",
            "identity",
            "enroll",
            "--session",
            "g",
            "--player",
            "p",
            "--db",
            str(tmp_path / "g.sqlite"),
        ],
    )
    assert main() != 0


@pytest.mark.parametrize("mode", ["half", "duplex", "ptt"])
async def test_camera_off_works_in_voice_modes(mode, monkeypatch):
    import asyncio
    from argparse import Namespace
    from types import SimpleNamespace

    from numen import voice
    from numen.cli import _voice
    from numen.providers import audio

    stopped = asyncio.Event()

    async def disable():
        stopped.set()

    class TestDevice:
        sample_rate = 16000

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def listen(self, mic):
            controls[0]()
            await asyncio.wait_for(stopped.wait(), 1)

    from numen.playback import VoiceHealth

    TestDevice.health = VoiceHealth()
    controls = []
    loop = asyncio.get_running_loop()
    monkeypatch.setattr(loop, "add_reader", lambda fd, cb: controls.append(cb))
    monkeypatch.setattr(loop, "remove_reader", lambda fd: None)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdin, "readline", lambda: "/camera-off\n")
    for name in ("Whisper", "Piper", "Microphone", "Speaker", "WebRTCVAD", "ReferenceEcho"):
        monkeypatch.setattr(audio, name, TestDevice)
    monkeypatch.setattr(voice, "VoiceSession", TestDevice)
    await _voice(
        SimpleNamespace(disable_camera=disable),
        SimpleNamespace(language="en"),
        Namespace(
            camera="on",
            voice_mode=mode,
            piper_voice=None,
            audio_models=Path("."),
            speed=1,
            vad=2,
            echo_threshold=0.65,
            endpoint_ms=440,
            onset_ms=100,
            timings=False,
        ),
    )
    assert stopped.is_set()


def test_larpstack_closed_plan_runs_without_memory_or_embedding_calls(tmp_path):
    game = tmp_path / "game"
    game.mkdir()
    (game / "brief.md").write_text("<!-- id:opening -->\nHIDDEN")
    pack = "characters/oracle"
    draft = cli("larpstack-plan", game, "--character", pack)
    assert draft.returncode == 0, draft.stderr
    assert '"opening": "gm_only"' in draft.stdout and "HIDDEN" not in draft.stdout
    access = tmp_path / "access.json"
    access.write_text(draft.stdout)
    run = cli(
        "run",
        "--character",
        pack,
        "--larpstack",
        game,
        access,
        "--embeddings",
        "http://127.0.0.1:1/v1",
        stdin="Hello\n/quit\n",
    )
    assert run.returncode == 0, run.stderr
    assert "0 accessible chunks" in run.stderr
    assert "Кто потревожил" in run.stdout
