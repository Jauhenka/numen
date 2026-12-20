"""Explicitly opt in to CPU-model checks and separately to a short audible device test."""

import asyncio
import os
from pathlib import Path
from time import monotonic

import pytest

from numen.providers.audio import MicFrame, SpeechFrame, VoicedSegment

ROOT = Path(os.getenv("NUMEN_AUDIO_MODELS", ".tools/voices"))


def phrase(text):
    return VoicedSegment(
        voice_id="oracle_01", text=text, turn_id="test", segment_id="clip", at_s=monotonic()
    )


async def synthetic(chunk):
    import numpy as np

    data = np.frombuffer(chunk.pcm, "<i2")
    pcm = (
        np.interp(
            np.arange(0, len(data), chunk.sample_rate / 16000), np.arange(len(data)), data
        )
        .astype("<i2")
        .tobytes()
    )
    for i in range(0, len(pcm) + 9600, 640):
        yield SpeechFrame(
            utterance_id="test",
            at_s=i / 32000,
            pcm=pcm[i : i + 640].ljust(640, b"\0"),
            final=i + 640 >= len(pcm) + 9600,
        )


@pytest.mark.skipif(os.getenv("NUMEN_TEST_AIDAR") != "1", reason="needs local Silero v5.6")
async def test_mirror_aidar():
    import numpy as np

    from numen.config import load_character
    from numen.providers.audio import SileroAidar

    pack = load_character(Path("characters/mirror"))
    tts = SileroAidar(ROOT / "v5_6_ru.pt")
    for text, emotion in [
        (pack.persona.opening, "curiosity"),
        (pack.behavior.object_reactions[0].text, "fear"),
    ]:
        segment = phrase(text).model_copy(
            update={"voice_id": "mirror_deep", "emotion": emotion}
        )
        (clip,) = [chunk async for chunk in tts.synthesize(segment)]
        pcm = np.frombuffer(clip.pcm, "<i2")
        assert clip.sample_rate == 24000 and len(pcm) > 3 * clip.sample_rate
        assert pcm[0] == pcm[-1] == 0
        assert 1000 < np.abs(pcm).max() <= 32000


@pytest.mark.skipif(os.getenv("NUMEN_TEST_VOICE") != "1", reason="needs local speech models")
@pytest.mark.parametrize(
    ("language", "voice", "text"),
    [
        ("ru", "ru_RU-dmitri-medium", "Привет. Как тебя зовут?"),
        ("en", "en_US-ljspeech-medium", "Hello, can you hear me?"),
        ("ru", "ru_RU-denis-medium", "Доброе утро, капитан."),
    ],
)
async def test_local_speech_models(language, voice, text):
    from numen.providers.audio import Piper, ReferenceEcho, WebRTCVAD, Whisper

    tts = Piper(ROOT / ("vits-piper-" + voice))
    stt = Whisper(ROOT / "sherpa-onnx-whisper-tiny", language)
    vad = WebRTCVAD()
    start = monotonic()
    (chunk,) = [c async for c in tts.synthesize(phrase(text))]
    duration = len(chunk.pcm) / (2 * chunk.sample_rate)
    tts_rtf = (monotonic() - start) / duration
    frames = [f async for f in synthetic(chunk)]
    assert any(vad(frame) for frame in frames)
    echo = ReferenceEcho()
    for frame in frames:
        echo.observe(frame.pcm, 16000, frame.at_s)
        if any(frame.pcm) and max(memoryview(frame.pcm).cast("h")) > 2000:
            assert echo(frame)
            break
    start = monotonic()
    results = [r async for r in stt.transcribe(synthetic(chunk))]
    stt_rtf = (monotonic() - start) / duration
    print(voice, duration, tts_rtf, stt_rtf, results[-1].text)
    assert results[-1].text.strip() and results[-1].final
    assert sum(r.final for r in results) == 1


@pytest.mark.skipif(
    os.getenv("NUMEN_TEST_AUDIO_DEVICES") != "1", reason="opens microphone and plays sound"
)
async def test_audio_devices():
    from numen.providers.audio import Microphone, Piper, ReferenceEcho, Speaker, WebRTCVAD

    tts = Piper(ROOT / "vits-piper-ru_RU-dmitri-medium")
    (chunk,) = [c async for c in tts.synthesize(phrase("Привет. Как тебя зовут?"))]
    echo = ReferenceEcho()
    vad = WebRTCVAD()
    async with Speaker(chunk.sample_rate, reference=echo) as sink, Microphone() as mic:

        async def count():
            blocks = voiced = matched = 0
            async for frame in mic:
                assert isinstance(frame, MicFrame)
                blocks += 1
                voiced += int(vad(frame))
                matched += int(echo(frame))
                if blocks >= 125:
                    return voiced, matched

        async with asyncio.timeout(6):
            capture = asyncio.create_task(count())
            try:
                await sink.play(chunk)
                play = asyncio.create_task(sink.play(chunk))
                await asyncio.sleep(0.2)
                start = monotonic()
                await sink.stop(chunk.turn_id)
                with pytest.raises(asyncio.CancelledError):
                    await play
                print(
                    "sink stop ms",
                    (monotonic() - start) * 1000,
                    "voiced, reference matches",
                    await capture,
                )
            finally:
                capture.cancel()


@pytest.mark.skipif(
    os.getenv("NUMEN_TEST_VOICE_LLM") != "1",
    reason="requires local speech models and Qwen server",
)
@pytest.mark.parametrize(
    ("language", "voice", "question"),
    [
        ("ru", "ru_RU-dmitri-medium", "Кто ты? Ответь одним словом."),
        ("en", "en_US-ljspeech-medium", "Hello, what is your name?"),
    ],
)
async def test_local_voice_turn(language, voice, question):
    """Synthetic input with light seeded noise. No live recording or physical playback."""
    import numpy as np

    from numen.config import load_character
    from numen.providers.audio import FakeSink, Piper, WebRTCVAD, Whisper
    from numen.providers.llm import LocalLLM
    from numen.runtime import Runtime
    from numen.voice import VoiceSession

    pack = load_character(Path(__file__).resolve().parents[2] / "characters/oracle").model_copy(
        update={"language": language}
    )
    model = LocalLLM(
        model=os.getenv("NUMEN_MODEL", "qwen4"),
        base_url=os.getenv("NUMEN_BASE_URL", "http://127.0.0.1:18035/v1"),
        max_tokens=40,
    )
    game = Runtime(pack, model, session_id="smoke")
    tts = Piper(ROOT / ("vits-piper-" + voice))
    stt = Whisper(ROOT / "sherpa-onnx-whisper-tiny", language)
    (sound,) = [c async for c in tts.synthesize(phrase(question))]
    rng = np.random.default_rng(5)

    async def input_frames():
        async for frame in synthetic(sound):
            samples = np.frombuffer(frame.pcm, "<i2") + rng.normal(0, 80, 320)
            yield MicFrame(
                at_s=monotonic(), pcm=samples.clip(-32768, 32767).astype("<i2").tobytes()
            )
        for _ in range(60):
            yield MicFrame(at_s=monotonic(), pcm=bytes(640))

    async with VoiceSession(game, stt, tts, FakeSink(), vad=WebRTCVAD()) as session:
        await session.listen(input_frames())
        await asyncio.wait_for(session.flush(), 70)
        print(language, model.usage, game.timings, session.health, len(session.sink.played))
        assert model.usage and session.sink.played
        assert all(r.status == "segment.completed" for r in game.output.receipts)
        assert not session.health.text_fallback


@pytest.mark.skipif(os.getenv("NUMEN_TEST_VOICE") != "1", reason="requires WebRTC VAD")
async def test_background_noise():
    import numpy as np

    from numen.providers.audio import WebRTCVAD

    rng = np.random.default_rng(9)
    triggered = 0
    for _ in range(20):
        vad = WebRTCVAD()
        run = 0
        for i in range(50):
            frame = MicFrame(at_s=i / 50, pcm=rng.normal(0, 80, 320).astype("<i2").tobytes())
            run = run + 1 if vad(frame) else 0
            if run == 5:
                triggered += 1
                break
    print("synthetic noise starts", triggered, "/20")
    assert triggered == 0


@pytest.mark.skipif(
    os.getenv("NUMEN_TEST_AUDIO_DEVICES") != "1", reason="plays brief English speech"
)
async def test_english_barge_in():
    from numen.config import load_character
    from numen.providers.audio import Piper, Speaker, Transcript, WebRTCVAD, Whisper
    from numen.providers.llm import FakeLLM, LLMChunk
    from numen.runtime import Runtime
    from numen.voice import VoiceSession

    tts = Piper(ROOT / "vits-piper-en_US-ljspeech-medium")
    recognizer = Whisper(ROOT / "sherpa-onnx-whisper-tiny", "en")
    model = FakeLLM([LLMChunk(text="Hello, can you hear me?")])
    runtime = Runtime(
        load_character(Path(__file__).resolve().parents[2] / "characters/oracle"),
        model,
        session_id="device",
    )
    async with (
        Speaker(tts.sample_rate) as sink,
        VoiceSession(runtime, recognizer, tts, sink, vad=WebRTCVAD()) as session,
    ):
        async with asyncio.timeout(6):
            await session.begin("one")
            await session.transcript(
                Transcript(utterance_id="one", text="Hello", at_s=monotonic(), final=True)
            )
            while not any(m.openness > 0.02 for m in session.mouth):
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.35)
            start = monotonic()
            await session.begin("interrupt")
            await session.flush()
            print("semantic onset to adapter idle ms", (monotonic() - start) * 1000)
            assert session.mouth[-1].openness == 0
            assert runtime.output.receipts[-1].status == "segment.cancelled"
            assert runtime.output.receipts[-1].delivered_end is None
            assert not session.health.text_fallback
