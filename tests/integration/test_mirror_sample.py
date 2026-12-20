import re
import subprocess
import sys
from pathlib import Path

from numen.config import load_character

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT / "characters/mirror"


def sample(*args, lines="", pack=PACK):
    return subprocess.run(
        [sys.executable, str(pack / "sample.py"), *args],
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


def test_english_walkthrough():
    folder = ROOT / "characters/mirror_en"
    config = load_character(folder)
    transcript = sample(pack=folder)
    assert config.language == "en"
    assert not re.search(r"[А-Яа-яЁё]", transcript)
    assert transcript.count("Mirror [fear]") == 1
    for riddle in config.behavior.public_riddles:
        assert riddle.question in transcript
        assert riddle.reward in transcript
    assert transcript.count("Mirror [joy]") == 6
    assert "already solved" in transcript


def test_english_interactive():
    folder = ROOT / "characters/mirror_en"
    riddle = next(r for r in load_character(folder).behavior.public_riddles if not r.names)
    transcript = sample(
        "--play",
        pack=folder,
        lines="Hello, I'm Maya!\n/cat\nWhat's my name?\nA bell\nRepeat the riddle\nIt's an echo!\nCall me Maya\n/quit\n",
    )
    assert riddle.retry in transcript
    assert "remembers your name, Maya" in transcript
    assert transcript.count(riddle.question) == 2
    assert transcript.count(riddle.reward) == 1
    assert "already solved" in transcript
    assert not re.search(r"[А-Яа-яЁё]", transcript)
