import asyncio
from pathlib import Path

from numen.config import load_character
from numen.contracts import Event
from numen.providers.audio import (
    AudioChunk,
    FakeSink,
    MicFrame,
    Transcript,
)
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime
from numen.voice import VoiceSession

PACK = load_character(Path(__file__).resolve().parents[2] / "characters/oracle")
SOUND = b"\x00\x20" * 320
QUIET = bytes(640)


def transcript(utterance="one", text="Привет", final=True):
    return Transcript(utterance_id=utterance, at_s=1, text=text, final=final)


def chunk(segment, end=None):
    return AudioChunk(
        turn_id=segment.turn_id,
        segment_id=segment.segment_id,
        at_s=2,
        pcm=SOUND,
        sample_rate=16000,
        delivered_end=end,
    )


class Synth:
    async def synthesize(self, segment):
        yield chunk(segment)


class Recognizer:
    async def transcribe(self, audio_stream):
        async for frame in audio_stream:
            if frame.final:
                yield transcript(frame.utterance_id)
            else:
                yield transcript(frame.utterance_id, "draft", False)


async def frames(*blocks):
    for index, block in enumerate(blocks):
        yield MicFrame(at_s=index / 50, pcm=block)


def session(**options):
    llm = FakeLLM([LLMChunk(text="Слушаю.")])
    game = Runtime(PACK, llm, session_id="voice", clock=lambda: 3)
    voice = VoiceSession(
        game,
        Recognizer(),
        options.pop("tts", Synth()),
        options.pop("sink", FakeSink()),
        vad=lambda f: f.pcm == SOUND,
        **options,
    )
    return voice, llm


async def test_partial_transcript_not_committed():
    voice, llm = session()
    async with voice:
        await voice.begin("one")
        before = voice.runtime.state.revision
        await voice.transcript(transcript(final=False))
        assert not llm.requests
        assert not voice.sink.played
        assert voice.runtime.state.revision == before


async def test_final_speech_produces_audio():
    voice, llm = session()
    async with voice:
        await voice.listen(frames(*([SOUND] * 10 + [QUIET] * 30)))
        await voice.flush()
        assert [r.messages[-1].content for r in llm.requests] == ["Привет"]
        (played,) = voice.sink.played
        (receipt,) = voice.runtime.output.receipts
        assert (played.turn_id, played.segment_id) == (receipt.turn_id, receipt.action_id)
        assert receipt.status == "segment.completed" and receipt.delivered_end == 7
        assert voice.mouth[0].openness > 0 and voice.mouth[-1].openness == 0
        assert voice.mouth[0].segment_id == played.segment_id


async def test_new_speech_stops_active_sink_and_ignores_stale_audio():
    waiting, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class Slow:
        async def synthesize(self, segment):
            yield chunk(segment, 2)
            waiting.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                await release.wait()
            try:
                yield chunk(segment)
            finally:
                closed.set()

    voice, _ = session(tts=Slow())
    async with voice:
        await voice.begin("one")
        await voice.transcript(transcript())
        await asyncio.wait_for(waiting.wait(), 3)
        try:
            await voice.begin("two")
            await asyncio.wait_for(voice.sink.stopped.wait(), 3)
            await asyncio.wait_for(voice.flush(), 3)
            assert voice.sink.stops == [voice.sink.played[0].turn_id]
            receipt = voice.runtime.output.receipts[-1]
            assert (receipt.status, receipt.delivered_end) == ("segment.cancelled", 2)
            assert voice.mouth[-1].openness == 0
        finally:
            release.set()
        await asyncio.wait_for(closed.wait(), 3)
        assert len(voice.sink.played) == 1


async def test_self_echo_does_not_start_turn():
    voice, llm = session(mode="duplex", echo=lambda frame: True)
    async with voice:
        await voice.listen(frames(*([SOUND] * 20 + [QUIET] * 30)))
        await voice.flush()
        assert voice.runtime.state.revision == 0
        assert not llm.requests and voice.health.echo_frames >= 20


async def test_microphone_disconnect_text_fallback():
    async def broken():
        async for frame in frames(*([SOUND] * 10)):
            yield frame
        raise OSError("microphone unplugged")

    voice, llm = session()
    async with voice:
        await voice.listen(broken())
        assert voice.health.text_fallback
        assert not voice.runtime.state.speaking
    await voice.runtime.handle(
        Event(
            event_id="typed",
            session_id="voice",
            character_id="oracle",
            type="text.input",
            payload={"text": "Hello"},
        )
    )
    assert [r.messages[-1].content for r in llm.requests] == ["Hello"]
    assert [a.payload.text async for a in voice.runtime.actions()] == ["Слушаю."]


async def test_tts_failure_health_without_false_delivery():
    class Broken:
        async def synthesize(self, segment):
            raise RuntimeError("secret prompt")
            yield

    voice, _ = session(tts=Broken())
    async with voice:
        await voice.begin("one")
        await voice.transcript(transcript())
        await voice.flush()
        assert voice.health.tts == "failed"
        assert "secret" not in repr(voice.health)
        assert not voice.sink.played
        (receipt,) = voice.runtime.output.receipts
        assert receipt.status == "segment.cancelled" and receipt.delivered_end == 0


async def test_noise_and_stale_finals_are_ignored():
    voice, llm = session()
    async with voice:
        await voice.listen(frames(SOUND, SOUND, *([QUIET] * 30)))
        assert voice.runtime.state.revision == 0
        await voice.begin("old")
        await voice.begin("new")
        await voice.transcript(transcript("old"))
        await voice.transcript(transcript("new", "Hello"))
        await voice.transcript(transcript("new", "Hello"))
        await voice.flush()
        assert [r.messages[-1].content for r in llm.requests] == ["Hello"]


async def test_interrupt_during_sink_playback_keeps_unknown_range():
    class Blocked(FakeSink):
        def __init__(self):
            super().__init__()
            self.start = asyncio.Event()

        async def play(self, chunk):
            self.start.set()
            await asyncio.Event().wait()

    voice, _ = session(sink=Blocked())
    async with voice:
        await voice.begin("one")
        await voice.transcript(transcript())
        await asyncio.wait_for(voice.sink.start.wait(), 3)
        await voice.runtime.interrupt("stop")
        await asyncio.wait_for(voice.sink.stopped.wait(), 3)
        await voice.flush()
        (receipt,) = voice.runtime.output.receipts
        assert receipt.status == "segment.cancelled" and receipt.delivered_end is None
        assert voice.mouth[-1].openness == 0


async def test_ptt_transmits_only_while_pressed():
    seen = []

    class Capture:
        async def transcribe(self, stream):
            async for frame in stream:
                seen.append(frame.pcm)
            yield transcript(frame.utterance_id)

    async def source():
        for i in range(12):
            yield MicFrame(
                at_s=i / 50, pcm=SOUND if 3 <= i < 9 else b"ab" * 320, pressed=3 <= i < 9
            )

    voice, llm = session(mode="ptt")
    voice.recognizer = Capture()
    async with voice:
        await voice.listen(source())
        await voice.flush()
        assert seen == [SOUND] * 6 + [QUIET]
        assert len(llm.requests) == 1


async def test_late_stt_cannot_talk_after_interruption():
    voice, llm = session()
    async with voice:
        await voice.begin("one")
        await voice.runtime.interrupt("pause")
        await voice.transcript(transcript())
        assert not llm.requests and not voice.runtime.state.speaking


async def test_driver_failure_does_not_confirm_delivery():
    class Broken(FakeSink):
        async def play(self, chunk):
            raise OSError("unplugged")

    voice, _ = session(sink=Broken())
    async with voice:
        await voice.begin("one")
        await voice.transcript(transcript())
        await voice.flush()
        assert voice.health.speaker == "failed" and voice.health.text_fallback
        assert voice.runtime.output.receipts[-1].status == "segment.cancelled"


async def test_disconnect_during_generation_does_not_leave_fallback_listening():
    started = asyncio.Event()

    class Paused:
        async def stream(self, request):
            if request.messages[-1].content != "Hello":
                started.set()
                await asyncio.Event().wait()
            yield LLMChunk(text="OK.")

    async def mic():
        async for frame in frames(*([SOUND] * 10 + [QUIET] * 30)):
            yield frame
        await asyncio.wait_for(started.wait(), 3)
        raise OSError("unplugged")

    game = Runtime(PACK, Paused(), session_id="voice")
    async with VoiceSession(
        game, Recognizer(), Synth(), FakeSink(), vad=lambda f: f.pcm == SOUND
    ) as voice:
        await voice.listen(mic())
    assert not game.state.speaking
    await game.handle(
        Event(
            event_id="typed",
            session_id="voice",
            character_id="oracle",
            type="text.input",
            payload={"text": "Hello"},
        )
    )
    assert [a.payload.text async for a in game.actions()] == ["OK."]


async def test_no_stt_on_own_playback_or_acoustic_tail():
    voice, llm = session(mode="half")
    async with voice:
        voice.playback.active = True
        await voice.listen(frames(*([SOUND] * 10 + [QUIET] * 30)))
        voice.playback.active = False
        voice.playback.last_sound = 0
        await voice.listen(frames(*([SOUND] * 10 + [QUIET] * 30)))
        await voice.flush()
        assert not llm.requests and voice.runtime.state.revision == 0


async def test_stt_error_health_closes_utterance():
    class Broken:
        async def transcribe(self, frames):
            raise ValueError("private")
            yield

    voice, llm = session()
    voice.recognizer = Broken()
    async with voice:
        await voice.listen(frames(*([SOUND] * 10 + [QUIET] * 30)))
        await voice.flush()
        assert voice.health.stt == "failed" and voice.health.text_fallback
        assert not llm.requests and not voice.runtime.state.speaking


async def test_output_suppressed_after_rejected_synthesis_ids():
    class Invalid:
        async def synthesize(self, segment):
            yield chunk(segment).model_copy(update={"turn_id": "wrong"})

    voice, _ = session(tts=Invalid())
    async with voice:
        await voice.begin("one")
        await voice.transcript(transcript())
        await voice.flush()
        assert not voice.sink.played and voice.health.tts == "failed"
        assert voice.runtime.output.receipts[-1].delivered_end == 0


async def test_configured_language_wins_over_pack_style_for_speech():
    provider = FakeLLM([LLMChunk(text="Hello.")])
    game = Runtime(PACK.model_copy(update={"language": "en"}), provider, session_id="voice")
    async with VoiceSession(
        game, Recognizer(), Synth(), FakeSink(), vad=lambda _: True
    ) as voice:
        await voice.begin("one")
        await voice.transcript(transcript(text="Hello"))
        await voice.flush()
    system = provider.requests[0].messages[0].content
    assert "only in English" in system and "one short sentence" in system


async def test_rejected_speech_is_visible_to_operator():
    provider = FakeLLM([LLMChunk(text="<invalid>")])
    game = Runtime(PACK, provider, session_id="voice")
    async with VoiceSession(
        game, Recognizer(), Synth(), FakeSink(), vad=lambda _: True
    ) as voice:
        await voice.begin("one")
        await voice.transcript(transcript())
        await voice.flush()
        assert voice.health.model == "rejected" and not voice.sink.played
