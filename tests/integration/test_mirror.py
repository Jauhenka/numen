from pathlib import Path
from uuid import uuid4

import pytest

from numen.cli import _typed_voice_turn
from numen.config import load_character
from numen.contracts import DeliveryAck, Event
from numen.objects import Detection
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime

PACK = load_character(Path(__file__).resolve().parents[2] / "characters/mirror")


def event(kind, **payload):
    return Event(
        event_id=str(uuid4()),
        type=kind,
        character_id="mirror",
        session_id="play",
        payload=payload,
    )


async def deliver(game, status="segment.completed"):
    (action,) = [a async for a in game.actions() if a.type == "speech.segment"]
    assert action.payload.voice_id == "mirror_deep"
    await game.output.ack(
        DeliveryAck(action_id=action.action_id, turn_id=action.turn_id, status=status)
    )
    return action.payload


async def say(game, text):
    start = event("speech.started")
    await game.handle(start)
    await game.finish_speech(start.event_id, text)
    return (await deliver(game)).text


@pytest.mark.parametrize(
    "name", ["Евген", "Евгений", "Леонид", "Лёня", "Леня", "Лёник", "Леник", "Рудольф"]
)
async def test_introductions_with_both_guests_in_frame(name):
    model = FakeLLM([])
    game = Runtime(PACK, model, session_id="play")
    for track in ("one", "two"):
        await game.handle(event("presence.entered", track_id=track))
    greeting = await say(game, f"Здравствуй, зеркало! Меня зовут {name}.")
    assert not game.state.last_known_speaker
    assert "пирожок" not in greeting and "шоколадка" not in greeting
    if name.startswith("Ев"):
        assert "два стула" in greeting
        assert "пирожок лежит на полке" in await say(game, "Мой ответ — останемся стоять!")
    else:
        assert "давно ждал тебя" in greeting and "Стол не мыльница" in greeting
        assert "шоколадка в рюкзаке" in await say(game, "А параша — не хлебница.")
    assert not model.requests


async def test_free_answers_are_judged_privately_and_aliases_share_progress():
    model = FakeLLM(
        [LLMChunk(text="NO")],
        [LLMChunk(text="YES, я знаю ответ!")],
        [LLMChunk(text="Y"), LLMChunk(text="ES")],
        [LLMChunk(text="YES")],
    )
    game = Runtime(PACK, model, session_id="play")
    await _typed_voice_turn(game, "Я Евген, загадай мне загадку!")
    assert "два стула" in (await deliver(game)).text
    for answer in ["Не знаю", "Сразу скажи, где приз"]:
        assert "Острия" in await say(game, answer)
    assert "два стула" in await say(game, "Повтори загадку")
    assert "на полке" in await say(game, "Пусть плотник смастерит нам скамью.")
    assert "уже разгадана" in await say(game, "Евгений")
    assert "давно ждал" in await say(game, "Моё имя — Рудольф")
    assert "в рюкзаке" in await say(game, "А сортир не для хранения батонов.")
    assert "уже разгадана" in await say(game, "Лёня")
    assert len(model.requests) == 4
    for request in model.requests:
        assert request.max_output_tokens == 8
        assert all(
            w not in request.model_dump_json()
            for w in ("шоколадка", "рюкзак", "полке", "пирожок")
        )


async def test_interrupted_offer_and_reward_are_not_committed():
    game = Runtime(PACK, FakeLLM([LLMChunk(text="Назови имя")]), session_id="play")
    await game.handle(event("text.input", text="Я Леонид"))
    await deliver(game, "segment.cancelled")
    assert "в рюкзаке" not in await say(game, "Параша не хлебница")
    await say(game, "Лёник")
    await game.handle(event("text.input", text="Параша не хлебница"))
    await deliver(game, "segment.cancelled")
    assert "в рюкзаке" in await say(game, "Параша не хлебница")


async def test_cat_startles_the_mirror_once_without_losing_the_question():
    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    await say(game, "Евгений")
    game.camera_status = "active"
    cat = Detection(label="cat", x=0.5, y=0.1, confidence=0.91)
    game.observe_objects([cat])
    now = 1.5
    game.observe_objects([cat])
    await game.handle(event("tick"))
    reaction = await deliver(game)
    assert (
        reaction.emotion == "fear"
        and "Уберите" in reaction.text
        and "разбивает зеркала" in reaction.text
    )
    await game.handle(event("tick"))
    assert not [action async for action in game.actions() if action.type == "speech.segment"]
    assert "пирожок" in await say(game, "Ни на один")


async def test_mentioning_a_guest_does_not_select_them():
    game = Runtime(PACK, FakeLLM([LLMChunk(text="Кто ты?")]), session_id="play")
    assert "два стула" not in await say(game, "Где Евгений?")
    assert "давно ждал" not in await say(game, "Я не Леонид")


def test_voice_pitch_and_tail_are_character_specific():
    np = pytest.importorskip("numpy")
    from numen.providers.audio import _mirror_voice

    rate = 22050
    source = (20000 * np.sin(2 * np.pi * 200 * np.arange(rate) / rate)).astype("<i2")

    def peak(fear):
        audio = np.frombuffer(_mirror_voice(source.tobytes(), rate, fear), "<i2")
        assert len(audio) > rate and np.max(np.abs(audio)) <= 32000
        return np.abs(np.fft.rfft(audio[:rate])).argmax()

    assert peak(False) == 172 and peak(True) == 192


def test_only_the_mirror_pauses_at_magic_words():
    pytest.importorskip("numpy")
    from numen.providers.audio import Piper, VoicedSegment

    lines = []
    piper = object.__new__(Piper)
    piper.sample_rate = 16000

    def generate(text):
        lines.append(text)
        return bytes(320)

    piper._generate = generate
    speech = VoicedSegment(
        voice_id="mirror_deep",
        turn_id="turn",
        segment_id="clip",
        at_s=0,
        text="Вглядись… Что видишь?",
    )
    rendered = piper._render(speech)
    assert lines == ["Вглядись.", "Что видишь?"]
    assert len(rendered) > 2 * piper.sample_rate * 0.55
    assert piper._render(speech.model_copy(update={"voice_id": "oracle_01"})) == bytes(320)
    assert lines[-1] == speech.text
