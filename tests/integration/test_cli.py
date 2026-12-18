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
