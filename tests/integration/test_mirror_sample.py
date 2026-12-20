import subprocess
import sys
from pathlib import Path

from numen.config import load_character

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "characters/mirror"


def sample(*args, lines=""):
    return subprocess.run(
        [sys.executable, str(PACK / "sample.py"), *args],
        input=lines,
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    ).stdout


def test_scripted_scene():
    config = load_character(PACK)
    transcript = sample()
    riddles = config.behavior.public_riddles
    for riddle in riddles:
        assert riddle.question in transcript
    assert transcript.count("Зеркало [fear]") == 1
    assert transcript.count("Зеркало [joy]") == len(riddles) + 1
    assert "уже разгадана" in transcript


def test_interactive_cat_does_not_erase_question():
    question = next(r for r in load_character(PACK).behavior.public_riddles if not r.names)
    transcript = sample(
        "--play", lines="Меня зовут Маша\n/cat\n/cat\nНе знаю\nПовтори загадку\nЭхо\n/quit\n"
    )
    assert transcript.count(question.question) == 2
    assert transcript.count("Зеркало [fear]") == 1
    assert transcript.index(question.retry) < transcript.index(question.reward)
