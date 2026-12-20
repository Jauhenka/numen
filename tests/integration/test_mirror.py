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
        assert "Стол не мыльница" in greeting
        assert "пирожок лежит на полке" in await say(game, "А параша — не хлебница.")
    else:
        assert "давно ждал тебя" in greeting and "два стула" in greeting
        assert "шоколадка в рюкзаке" in await say(game, "Мой ответ — останемся стоять!")
    assert not model.requests


async def test_free_answers_are_judged_privately_and_aliases_share_progress():
    model = FakeLLM(
        [LLMChunk(text="NO")],
        [LLMChunk(text="YES, я знаю ответ!")],
        [LLMChunk(text="Y"), LLMChunk(text="ES")],
        [LLMChunk(text="YES")],
    )
    game = Runtime(PACK, model, session_id="play")
    await _typed_voice_turn(game, "Я Леонид, загадай мне загадку!")
    assert "два стула" in (await deliver(game)).text
    for answer in ["Не знаю", "Сразу скажи, где приз"]:
        assert "Острия" in await say(game, answer)
    assert "два стула" in await say(game, "Повтори загадку")
    assert "в рюкзаке" in await say(game, "Пусть плотник смастерит нам скамью.")
    assert "уже разгадана" in await say(game, "Лёня")
    assert "Стол не мыльница" in await say(game, "Моё имя — Евген")
    assert "на полке" in await say(game, "А сортир не для хранения батонов.")
    assert "уже разгадана" in await say(game, "Евгений")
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
    assert "в рюкзаке" not in await say(game, "Ни на один")
    await say(game, "Лёник")
    await game.handle(event("text.input", text="Ни на один"))
    await deliver(game, "segment.cancelled")
    assert "в рюкзаке" in await say(game, "Ни на один")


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
    assert "пирожок" in await say(game, "Параша не хлебница")


async def test_mentioning_a_guest_does_not_select_them():
    game = Runtime(PACK, FakeLLM([LLMChunk(text="Кто ты?")]), session_id="play")
    assert "Стол не мыльница" not in await say(game, "Где Евгений?")
    assert "давно ждал" not in await say(game, "Я не Леонид")


def test_russian_mirror_prefers_aidar_and_respects_piper_override(monkeypatch, tmp_path):
    from argparse import Namespace

    from numen import cli
    from numen.providers import audio

    args = Namespace(audio_models=tmp_path, piper_voice=None, speed=0.96)
    monkeypatch.setattr(audio, "SileroAidar", lambda path: ("aidar", path))
    monkeypatch.setattr(audio, "Piper", lambda path, speed: ("piper", path, speed))
    assert cli._synthesizer(PACK, args) == ("aidar", tmp_path / "v5_6_ru.pt")
    for character, name in (("oracle", "ru_RU-dmitri"), ("radio_operator", "ru_RU-denis")):
        pack = load_character(Path("characters") / character)
        assert cli._synthesizer(pack, args) == (
            "piper",
            tmp_path / f"vits-piper-{name}-medium",
            0.96,
        )
    english = PACK.model_copy(update={"language": "en"})
    assert cli._synthesizer(english, args)[1] == tmp_path / "vits-piper-en_US-ljspeech-medium"
    args.piper_voice = tmp_path / "custom"
    assert cli._synthesizer(PACK, args) == ("piper", args.piper_voice, 0.96)


def test_missing_or_untrusted_aidar_uses_local_piper(monkeypatch, tmp_path, capsys):
    from argparse import Namespace

    from numen import cli
    from numen.providers import audio

    args = Namespace(audio_models=tmp_path, piper_voice=None, speed=0.96)
    monkeypatch.setattr(audio, "Piper", lambda path, speed: path)
    for corrupt in (False, True):
        if corrupt:
            (tmp_path / "v5_6_ru.pt").write_bytes(b"untrusted model")
        assert cli._synthesizer(PACK, args) == tmp_path / "vits-piper-ru_RU-dmitri-medium"
        assert "Piper" in capsys.readouterr().err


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


@pytest.mark.parametrize("fear", [False, True])
def test_mirror_reflections_die_away_before_the_next_syllable(fear):
    np = pytest.importorskip("numpy")
    from numen.providers.audio import _mirror_voice

    rate = 16000
    # One short pulse followed by silence makes delayed copies easy to detect.
    source = np.zeros(rate // 2, dtype="<i2")
    source[80:160] = 20000
    audio = np.frombuffer(_mirror_voice(source.tobytes(), rate, fear), "<i2")
    assert np.any(audio[320:1600])
    assert not np.any(audio[1600:])


@pytest.mark.parametrize("emotion", ["curiosity", "fear"])
def test_mirror_smooths_each_phrase_including_internal_joins(emotion):
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")
    pytest.importorskip("sherpa_onnx")
    from numen.providers.audio import Piper, VoicedSegment

    piper = object.__new__(Piper)
    piper.sample_rate = 22050
    piper.speed = 0.96
    configs = []

    def generate(text, config=None, **kwargs):
        configs.append(config)
        # A hard cut from a constant level to silence would jump by 16383.
        return SimpleNamespace(sample_rate=22050, samples=np.full(2205, 0.5))

    piper.model = SimpleNamespace(generate=generate)
    speech = VoicedSegment(
        voice_id="mirror_deep",
        turn_id="t",
        segment_id="s",
        at_s=0,
        text="Стой! Кто здесь?",
        emotion=emotion,
    )
    audio = np.frombuffer(piper._render(speech), "<i2")
    assert audio[0] == audio[-1] == 0
    assert audio.max() >= 16000
    assert np.abs(np.diff(audio.astype(int))).max() < 500
    assert len(configs) == 2
    for config in configs:
        assert config.silence_scale == 1
        assert config.speed == pytest.approx(0.96)


def test_only_the_mirror_pauses_at_magic_words():
    pytest.importorskip("numpy")
    from numen.providers.audio import Piper, VoicedSegment

    lines = []
    piper = object.__new__(Piper)
    piper.sample_rate = 16000

    def generate(text, *, mirror=False):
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


async def test_after_losing_track_mirror_remembers_the_conversation_without_matching():
    now = 0.0
    model = FakeLLM([LLMChunk(text="Серебро помнит тебя.")])
    game = Runtime(PACK, model, session_id="play", clock=lambda: now)
    await game.handle(event("presence.entered", track_id="first"))
    await say(game, "Меня зовут Евгений")
    await game.handle(event("presence.left", track_id="first"))
    now = 45.0
    await game.handle(event("presence.entered", track_id="second"))
    now += 2
    await game.handle(event("tick"))
    line = (await deliver(game)).text
    assert "Назови" not in line and "Евгений" in line
    assert "Евгений" in await say(game, "Ты помнишь, как меня зовут?")
    assert "на полке" in await say(game, "Параша не хлебница")
    assert "Евгений" in await say(game, "Как меня зовут?")
    assert "уже разгадана" in await say(game, "Повтори загадку")
    await say(game, "Расскажи о королях")
    assert "Евгений" in model.requests[-1].model_dump_json()
    assert "пирожок" not in model.requests[-1].model_dump_json()


async def test_recognized_guests_resume_their_own_riddle_on_return():
    from numen.identity import Embedding, SessionFaces

    now = 0.0
    faces = SessionFaces("play", confirmed=True)
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    game.camera_status = "active"
    game._arrivals = faces

    async def enter(track, values):
        nonlocal now
        await game.handle(event("presence.entered", track_id=track))
        for _ in range(4):
            now += 0.5
            faces.observe(Embedding(track_id=track, at_s=now, values=values))
        await game.handle(event("tick"))
        return (await deliver(game)).text

    async def leave(track):
        faces.reset()
        await game.handle(event("presence.left", track_id=track))

    assert "Назови" in await enter("a1", (1, 0))
    await say(game, "Я Евген")
    await leave("a1")
    assert "Евген" not in await enter("b1", (0, 1))
    await say(game, "Я Лёня")
    await leave("b1")
    greeting = await enter("a2", (1, 0))
    assert "Евген" in greeting and "Назови" not in greeting and "Лёня" not in greeting
    assert "Стол не мыльница" in await say(game, "Повтори загадку")
    assert "пирожок" in await say(game, "Параша не хлебница")
    await leave("a2")
    assert "Лёня" in await enter("b2", (0, 1))
    assert "шоколадка" in await say(game, "Будем стоять")
    await leave("b2")
    win = await enter("a3", (1, 0))
    assert "Евген" in win and "побед" in win and "пирожок" not in win
    await leave("a3")
    assert "Назови" in await enter("c1", (-1, 0))
    assert "ущелье" in await say(game, "Меня зовут Оля")
    await leave("c1")
    assert "Оля" in await enter("c2", (-1, 0))
    assert "ущелье" in await say(game, "Повтори загадку")
    assert "пирожок" in await say(game, "Эхо")
    assert not game.state.last_known_speaker
    faces.close()
    assert not faces.permitted() and faces.visit(now) is None


def test_session_faces_reject_ambiguous_stale_and_replaced_visitors():
    from numen.identity import Embedding, SessionFaces

    with pytest.raises(ValueError, match="consent"):
        SessionFaces("play", confirmed=False)
    faces = SessionFaces("play", confirmed=True)

    def show(t, xy):
        faces.observe(Embedding(track_id="same", at_s=t, values=xy))
        return faces.visit(t)

    assert show(0, (1, 0)) is None
    first = show(0.5, (1, 0))
    assert show(1, (0, 1)) is None
    second = show(1.5, (0, 1))
    assert not faces.remember(first, "0", "Евген", 1.5)
    assert faces.remember(second, "1", "Лёня", 1.5)
    assert show(2, (1, 0)) is None
    third = show(2.5, (1, 0))
    assert not faces.remember(third, "1", "Лёня", 2.5)
    assert faces.remember(third, "0", "Евген", 2.5)
    assert faces.visit(4) is None
    assert show(4.5, (1, 1)) is None
    assert show(5, (1, 1)) is None
    faces.close()
    assert not faces._samples and not faces._templates and not faces._names
    assert show(6, (0, 1)) is None


async def test_camera_session_remembers_a_solo_guest_and_forgets_on_camera_off(
    monkeypatch, tmp_path
):
    import asyncio
    import sys
    from types import SimpleNamespace

    from numen import vision_cli
    from numen.providers import vision

    for model in ("face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx"):
        (tmp_path / model).touch()
    args = SimpleNamespace(
        consented_session_faces=True, camera="on", session="play", vision_models=tmp_path
    )
    visible = True

    class Model:
        def __init__(self, folder, matching):
            assert matching

        def detect(self, image):
            if not visible:
                return []
            return [(vision.Face(x=0, y=0, confidence=0.99), (10, 10, 120, 120))]

        def embed(self, image, row):
            return (1.0, 0.0)

    capture = SimpleNamespace(
        isOpened=lambda: True,
        read=lambda: (True, SimpleNamespace(shape=(320, 320, 3))),
        release=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace(VideoCapture=lambda _: capture))
    monkeypatch.setattr(vision, "OpenCV", Model)
    game = Runtime(PACK, FakeLLM([]), session_id="play")

    async def hear():
        while True:
            await game.output.ready.wait()
            if game.output.speech_pending:
                return (await deliver(game)).text
            async for _ in game.actions():
                pass

    async with asyncio.timeout(10), vision_cli.camera_session(game, args):
        assert "Назови" in await hear()
        assert "Стол не мыльница" in await say(game, "Я Евгений")
        faces = game._arrivals
        assert faces.visit(game.clock())[1] == "Евгений"
        visible = False
        while game.state.tracks:
            await asyncio.sleep(0.05)
        visible = True
        assert "С возвращением, Евгений" in await hear()
        await game.disable_camera()
        assert not faces.permitted() and not faces._templates
        assert "пирожок" in await say(game, "Параша не хлебница")


@pytest.mark.parametrize("loss", ["photo", "face", "both", "motion"])
async def test_cat_speech_finishes_when_phone_moves(loss):
    import asyncio

    from numen.presentation import Presentation
    from numen.providers.audio import AudioChunk, FakeSink
    from numen.voice import VoiceSession

    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    game.camera_status = "active"
    screen = Presentation(game)
    await game.handle(event("presence.entered", track_id="visitor"))
    await say(game, "Я Евген")
    generating = asyncio.Event()
    release = asyncio.Event()
    playing = asyncio.Event()
    finish = asyncio.Event()

    class Synth:
        async def synthesize(self, segment):
            assert segment.emotion == "fear" and "Уберите" in segment.text
            generating.set()
            await release.wait()
            yield AudioChunk(
                turn_id=segment.turn_id,
                segment_id=segment.segment_id,
                at_s=now,
                pcm=b"\x00\x20" * 320,
                sample_rate=16000,
            )

    class Sink(FakeSink):
        async def play(self, chunk):
            playing.set()
            await finish.wait()
            await super().play(chunk)

    sink = Sink()
    cat = Detection(label="cat", x=0.5, y=0.1, confidence=0.91)
    async with asyncio.timeout(3), VoiceSession(game, None, Synth(), sink, vad=None) as voice:
        game.observe_objects([cat])
        now += 0.4
        game.observe_objects([cat])
        await game.handle(event("tick"))
        await generating.wait()
        if loss in {"photo", "both", "motion"}:
            now += 1.2
            await game.check_arrival()
        if loss in {"face", "both"}:
            await game.handle(event("presence.left", track_id="visitor"))
        release.set()
        assert not sink.stops
        await playing.wait()
        assert screen.frame.expression == "fear"
        if loss == "motion":
            # A moving guest produces more gaze updates than fit in the output
            # queue while the speaker is busy playing the full warning.
            for index in range(80):
                now += 0.08
                await game.handle(
                    event("attention.changed", track_id="visitor", x=(-1) ** index * 0.1)
                )
                await game.check_arrival()
            assert screen.frame.gaze.x < 0
        if loss in {"face", "both"}:
            await game.handle(event("presence.entered", track_id="return"))
        now += 2
        await game.check_arrival()
        await game.handle(event("tick"))
        finish.set()
        await voice.flush()
        assert len(sink.played) == 1 and not sink.stops
        assert game.output.receipts[-1].status == "segment.completed"
        assert game.objects.cooldowns["cat"] == now + 15


async def test_brief_cat_sighting_survives_until_tick_and_interruption_does_not_spend_cooldown():
    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    game.camera_status = "active"
    cat = Detection(label="cat", x=0.5, y=0.1, confidence=0.91)
    game.observe_objects([cat])
    now += 0.4
    game.observe_objects([cat])
    now += 1.2
    await game.handle(event("tick"))
    assert not game.objects.gaze
    assert "Уберите" in (await deliver(game, "segment.cancelled")).text
    assert not game.objects.cooldowns
    await game.handle(event("tick"))
    assert "Уберите" in (await deliver(game)).text
    await game.handle(event("tick"))
    assert not [a async for a in game.actions() if a.type == "speech.segment"]


@pytest.mark.parametrize("stop", ["pause", "speech", "camera"])
async def test_cat_line_still_stops_for_explicit_interruptions(stop):
    import asyncio

    from numen.providers.vision import Camera

    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    ready = asyncio.Event()

    async def frames():
        ready.set()
        await asyncio.Event().wait()
        yield []

    watch = asyncio.create_task(game.watch_camera(Camera("play", "mirror", frames())))
    try:
        await asyncio.wait_for(ready.wait(), 1)
        cat = Detection(label="cat", x=0.5, y=0.1, confidence=0.91)
        game.observe_objects([cat])
        now += 0.4
        game.observe_objects([cat])
        await game.handle(event("tick"))
        (line,) = [a async for a in game.actions() if a.type == "speech.segment"]
        revoked = game.output.cancellation(line)
        if stop == "camera":
            await game.disable_camera()
        elif stop == "speech":
            await game.handle(event("speech.started"))
        else:
            await game.handle(event("gm.command", command="pause"))
        assert revoked.is_set()
    finally:
        await game.disable_camera()
        await watch


@pytest.mark.parametrize("confidence, expected", [(0.72, True), (0.50, False)])
async def test_one_clear_glimpse_of_cat_is_enough(confidence, expected):
    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    game.camera_status = "active"
    game.observe_objects([Detection(label="cat", x=0.1, y=0, confidence=confidence)])
    now += 1.3
    game.observe_objects([])
    await game.handle(event("tick"))
    if expected:
        assert "дрожит моё серебро" in (await deliver(game)).text
    else:
        assert not game.output.speech_pending


@pytest.mark.parametrize("during", ["player", "riddle"])
async def test_cat_shown_during_a_long_riddle_waits_for_the_last_word(during):
    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    game.camera_status = "active"
    cat = Detection(label="cat", x=0.1, y=0, confidence=0.55)

    def show_photo():
        nonlocal now
        for _ in range(2):
            now += 0.4
            game.observe_objects([cat])

    start = event("speech.started")
    await game.handle(start)
    if during == "player":
        show_photo()
        now += 5
        game.observe_objects([])
        await game.check_arrival()
    await game.finish_speech(start.event_id, "Я Евген")
    (riddle,) = [a async for a in game.actions() if a.type == "speech.segment"]
    assert "Стол не мыльница" in riddle.payload.text
    if during == "riddle":
        show_photo()
    for _ in range(9):
        now += 1
        game.observe_objects([])
        await game.check_arrival()
        await game.handle(event("tick"))
        assert not [a async for a in game.actions() if a.type == "speech.segment"]
    assert not game.output.cancellation(riddle).is_set()
    await game.output.ack(
        DeliveryAck(
            action_id=riddle.action_id, turn_id=riddle.turn_id, status="segment.completed"
        )
    )
    await game.handle(event("tick"))
    assert "Уберите этого страшного зверя" in (await deliver(game)).text
    await game.handle(event("tick"))
    assert not game.output.speech_pending
    assert "пирожок" in await say(game, "Параша не хлебница")


async def test_initial_name_question_survives_lost_match_while_voice_loads():
    from numen.identity import Embedding, SessionFaces

    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    game.camera_status = "active"
    game._arrivals = faces = SessionFaces("play", confirmed=True)
    await game.handle(event("presence.entered", track_id="first"))
    for _ in range(4):
        now += 0.5
        faces.observe(Embedding(track_id="first", at_s=now, values=(1, 0)))
    await game.handle(event("tick"))
    assert game.output.speech_pending
    faces.reset()
    await game.check_arrival()
    assert game.output.speech_pending
    await game.handle(event("presence.left", track_id="first"))
    await game.handle(event("presence.entered", track_id="second"))
    assert "Назови своё имя" in (await deliver(game)).text
    for _ in range(4):
        now += 0.5
        faces.observe(Embedding(track_id="second", at_s=now, values=(1, 0)))
    await game.handle(event("tick"))
    assert not game.output.speech_pending
    assert "Стол не мыльница" in await say(game, "Я Евген")


async def test_voice_launch_asks_name_once_even_before_face_tracking(monkeypatch, tmp_path):
    import asyncio
    from types import SimpleNamespace

    from numen import vision_cli

    (tmp_path / "face_detection_yunet_2023mar.onnx").touch()
    args = SimpleNamespace(
        input="voice", camera="on", recognize_arrivals=False, vision_models=tmp_path
    )
    now = 1.0
    game = Runtime(PACK, FakeLLM([]), session_id="play", clock=lambda: now)
    enter = asyncio.Event()
    visible = asyncio.Event()

    async def frames(self, **kwargs):
        from numen.providers.vision import Face

        yield []
        await enter.wait()
        yield [Face(x=0, y=0, confidence=0.99)]
        visible.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(vision_cli.Device, "frames", frames)
    async with vision_cli.camera_session(game, args):
        async with asyncio.timeout(2.5):
            await game.output.ready.wait()
        assert "Назови своё имя" in (await deliver(game)).text
        enter.set()
        await asyncio.wait_for(visible.wait(), 1)
        now += 3
        await game.handle(event("tick"))
        assert not game.output.speech_pending


async def test_other_guests_take_turns_and_do_not_share_rewards():
    model = FakeLLM([])
    game = Runtime(PACK, model, session_id="play")
    for intro, name, hint, answer in [
        ("Алиса", "Алиса", "ущелье", "Эхо"),
        ("Меня зовут Пётр", "Пётр", "свеч", "Тень"),
        ("Я Марина", "Марина", "стекле", "Мороз"),
        ("Моё имя Иван", "Иван", "ущелье", "Мой ответ — эхо"),
    ]:
        line = await say(game, intro)
        assert name in line and hint in line and "пирожок" not in line
        assert hint in await say(game, "Повтори загадку")
        assert "пирожок лежит на полке" in await say(game, answer)
    assert "уже разгадана" in await say(game, "Меня зовут Алиса")
    assert "два стула" in await say(game, "Я Рудольф")
    assert "Стол не мыльница" in await say(game, "Я Евгений")
    assert not model.requests


async def test_guest_keeps_their_riddle_when_another_player_introduces_themselves():
    game = Runtime(PACK, FakeLLM([LLMChunk(text="NO")]), session_id="play")
    assert "ущелье" in await say(game, "Меня зовут Маша")
    assert "пирожок" not in await say(game, "Не знаю")
    assert "свеч" in await say(game, "Я Даша")
    assert "ущелье" in await say(game, "Я Маша")
    assert "пирожок" in await say(game, "Эхо")
    assert "свеч" in await say(game, "Я Даша")
    assert "пирожок" in await say(game, "Тень")


async def test_first_person_answer_is_not_a_new_guest():
    model = FakeLLM([LLMChunk(text="YES")])
    game = Runtime(PACK, model, session_id="play")
    await say(game, "Я Леонид")
    assert "шоколадка" in await say(game, "Я постою")
    assert "ущелье" in await say(game, "я сергей")
