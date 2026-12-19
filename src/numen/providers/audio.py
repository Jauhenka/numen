"""Replaceable mono PCM16 audio boundaries. No hardware imports in the mock profile."""

import asyncio
import re
from collections import deque
from collections.abc import AsyncIterable, AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol

from pydantic import ConfigDict, Field, StrictBool, field_validator

from numen.contracts import Identifier, Record, SchemaVersion, SpeechSegment


class Timed(Record):
    schema_version: SchemaVersion = 1
    at_s: float = Field(ge=0)


class PCM(Timed):
    # Transient native buffers never enter graph state, receipts or diagnostics.
    model_config = ConfigDict(ser_json_bytes="base64", val_json_bytes="base64")
    pcm: bytes = Field(repr=False, min_length=2, max_length=2_880_000)

    @field_validator("pcm")
    @classmethod
    def aligned(cls, data):
        if len(data) % 2:
            raise ValueError("unaligned PCM16")
        return data


class MicFrame(PCM):
    """One 20 ms, 16 kHz capture block, before endpointing."""

    pcm: bytes = Field(repr=False, min_length=640, max_length=640)
    pressed: StrictBool = False


class SpeechFrame(MicFrame):
    utterance_id: Identifier
    final: StrictBool = False


class Transcript(Timed):
    utterance_id: Identifier
    text: str = Field(repr=False, max_length=4096)
    final: StrictBool


class VoicedSegment(SpeechSegment):
    turn_id: Identifier
    segment_id: Identifier
    at_s: float = Field(ge=0)
    schema_version: SchemaVersion = 1


class AudioChunk(PCM):
    turn_id: Identifier
    segment_id: Identifier
    sample_rate: int = Field(strict=True, ge=8000, le=48000)
    # Optional alignment supplied by a synthesizer, never estimated from duration.
    delivered_end: int | None = Field(default=None, strict=True, ge=0, le=1024)


class MouthTiming(Timed):
    turn_id: Identifier
    segment_id: Identifier
    openness: float = Field(ge=0, le=1)


class SpeechRecognizer(Protocol):
    def transcribe(
        self, audio_stream: AsyncIterable[SpeechFrame]
    ) -> AsyncIterator[Transcript]: ...


class SpeechSynthesizer(Protocol):
    def synthesize(self, segment: VoicedSegment) -> AsyncIterator[AudioChunk]: ...


class AudioSink(Protocol):
    async def play(self, chunk: AudioChunk) -> None:
        """Return only after playback. An aborted or failed write must raise."""
        ...

    async def stop(self, turn_id: str) -> None: ...


Monitor = Callable[[AudioChunk, bytes], None]


class FakeSink:
    """Instantaneous completion, for deterministic playback tests."""

    def __init__(self):
        self.played: list[AudioChunk] = []
        self.stops: list[str] = []
        self.stopped = asyncio.Event()

    async def play(self, chunk: AudioChunk) -> None:
        self.played.append(chunk)

    async def stop(self, turn_id: str) -> None:
        self.stops.append(turn_id)
        self.stopped.set()


class _CPU:
    """At most one native call per model, even when its caller was cancelled."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._pending = None

    async def run(self, fn, *args):
        async with self._lock:
            if self._pending and not self._pending.done():
                await asyncio.shield(self._pending)
            self._pending = asyncio.create_task(asyncio.to_thread(fn, *args))
            self._pending.add_done_callback(lambda t: None if t.cancelled() else t.exception())
            return await asyncio.shield(self._pending)


class Whisper:
    """Rolling local Whisper. Partial hypotheses never leave the media adapter."""

    def __init__(self, folder: Path, language: str = "ru"):
        import sherpa_onnx

        if language not in ("ru", "en"):
            raise ValueError("unsupported recognition language")
        enc, dec, tokens = (
            folder / f"tiny-{f}"
            for f in ("encoder.int8.onnx", "decoder.int8.onnx", "tokens.txt")
        )
        if not all(path.is_file() for path in (enc, dec, tokens)):
            raise FileNotFoundError("missing local Whisper files")
        self.model = sherpa_onnx.OfflineRecognizer.from_whisper(
            encoder=str(enc),
            decoder=str(dec),
            tokens=str(tokens),
            language=language,
            task="transcribe",
            num_threads=3,
            provider="cpu",
        )
        self.cpu = _CPU()

    def _decode(self, pcm):
        import numpy as np

        stream = self.model.create_stream()
        stream.accept_waveform(
            16000, np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        )
        self.model.decode_stream(stream)
        return stream.result.text.strip()

    async def transcribe(
        self, audio_stream: AsyncIterable[SpeechFrame]
    ) -> AsyncIterator[Transcript]:
        pcm = bytearray()
        uid = None
        async for frame in audio_stream:
            uid = uid or frame.utterance_id
            if uid != frame.utterance_id or len(pcm) >= 16 * 32000:
                raise ValueError("invalid recognition window")
            pcm.extend(frame.pcm)
            if frame.final or len(pcm) % 48000 == 0:
                text = await self.cpu.run(self._decode, bytes(pcm))
                yield Transcript(
                    utterance_id=uid, at_s=monotonic(), text=text, final=frame.final
                )
            if frame.final:
                return


def _mirror_voice(pcm: bytes, rate: int, fear: bool) -> bytes:
    """Lower the register at the original device rate, with a short hall tail."""
    import numpy as np

    source = np.frombuffer(pcm, dtype="<i2")
    # The frightened mirror speaks faster and has less reverberation.
    step = 0.96 if fear else 0.86
    voice = np.interp(np.arange(0, len(source), step), np.arange(len(source)), source)
    mix = np.pad(voice, (0, int(rate * 0.32)))
    for delay, gain in (
        (0.041, 0.14),
        (0.079, 0.10),
        (0.139, 0.08),
        (0.212, 0.05),
        (0.32, 0.035),
    ):
        offset = int(rate * delay)
        mix[offset : offset + len(voice)] += voice * gain * (0.5 if fear else 1)
    mix *= min(1, 32000 / max(1, np.abs(mix).max()))
    return mix.astype("<i2").tobytes()


class Piper:
    """One CPU voice selected by the operator, never from an untrusted pack path."""

    def __init__(self, folder: Path, speed: float = 1.0):
        import sherpa_onnx as s

        if not 0.5 <= speed <= 2:
            raise ValueError("speed must be in [0.5, 2]")
        model = folder / (folder.name.removeprefix("vits-piper-") + ".onnx")
        tokens = folder / "tokens.txt"
        data = folder / "espeak-ng-data"
        if not model.is_file() or not tokens.is_file() or not data.is_dir():
            raise FileNotFoundError("missing local Piper files")
        vits = s.OfflineTtsVitsModelConfig(
            model=str(model), tokens=str(tokens), data_dir=str(data)
        )
        self.model = s.OfflineTts(
            s.OfflineTtsConfig(
                model=s.OfflineTtsModelConfig(vits=vits, provider="cpu", num_threads=2)
            )
        )
        self.sample_rate = self.model.sample_rate
        self.speed = speed
        self.cpu = _CPU()

    def _generate(self, text):
        import numpy as np

        audio = self.model.generate(text, speed=self.speed)
        if audio.sample_rate != self.sample_rate or not len(audio.samples):
            raise RuntimeError("empty audio")
        return (np.clip(audio.samples, -1, 1) * 32767).astype("<i2").tobytes()

    def _render(self, segment: VoicedSegment):
        if segment.voice_id != "mirror_deep":
            return self._generate(segment.text)
        fear = segment.emotion == "fear"
        # Piper sometimes runs through an ellipsis. Keep the complete dramatic
        # line in one segment so the riddle advances only after its last word.
        pause = bytes(2 * round(self.sample_rate * (0.28 if fear else 0.55)))
        phrases = re.split(r"(?<=[…!]) +", segment.text, maxsplit=5)
        raw = pause.join(self._generate(part.replace("…", ".")) for part in phrases)
        return _mirror_voice(raw, self.sample_rate, fear)

    async def synthesize(self, segment: VoicedSegment) -> AsyncIterator[AudioChunk]:
        pcm = await self.cpu.run(self._render, segment)
        yield AudioChunk(
            turn_id=segment.turn_id,
            segment_id=segment.segment_id,
            at_s=monotonic(),
            sample_rate=self.sample_rate,
            pcm=pcm,
        )


class WebRTCVAD:
    def __init__(self, mode: int = 2):
        import webrtcvad

        self._vad = webrtcvad.Vad(mode)

    def __call__(self, frame: MicFrame) -> bool:
        return self._vad.is_speech(frame.pcm, 16000)


class ReferenceEcho:
    """Best-effort normalized correlation against recent mono speaker samples."""

    def __init__(self, threshold: float = 0.65):
        if not 0 < threshold <= 1:
            raise ValueError("invalid reference threshold")
        self.threshold = threshold
        self._audio = deque(maxlen=6400)
        self._last = -float("inf")

    def observe(self, pcm: bytes, rate: int, at_s: float):
        import numpy as np

        if at_s - self._last > 0.4:
            self._audio.clear()
        data = np.frombuffer(pcm, "<i2")
        self._audio.extend(
            np.interp(np.arange(0, len(data), rate / 16000), np.arange(len(data)), data)
        )
        self._last = at_s

    def __call__(self, frame: MicFrame) -> bool:
        import numpy as np

        if frame.at_s - self._last > 0.4 or len(self._audio) < 320:
            return False
        x = np.frombuffer(frame.pcm, "<i2").astype(np.float64)
        energy = x @ x
        if energy < 1:
            return False
        ref = np.asarray(self._audio)
        sums = np.cumsum(np.r_[0, ref * ref])
        power = sums[320:] - sums[:-320]
        corr = np.abs(np.correlate(ref, x)) / np.sqrt(np.maximum(power * energy, 1))
        return bool(corr.max() >= self.threshold)


class Microphone:
    """PortAudio callback to a bounded single-producer/single-consumer ring."""

    def __init__(self, device=None):
        self.device = device
        self.pressed = False
        self._ring = deque(maxlen=50)
        self._overflow = False

    def _capture(self, data, frames, timing, status):
        if status.input_overflow or len(self._ring) == self._ring.maxlen or frames != 320:
            self._overflow = True
            return
        self._ring.append((monotonic(), bytes(data), self.pressed))

    async def __aenter__(self):
        import sounddevice as sd

        self.stream = await asyncio.to_thread(
            sd.RawInputStream,
            device=self.device,
            channels=1,
            dtype="int16",
            samplerate=16000,
            blocksize=320,
            callback=self._capture,
        )
        try:
            await asyncio.to_thread(self.stream.start)
        except BaseException:
            self.stream.close()
            raise
        return self

    async def __aexit__(self, *exc):
        await asyncio.to_thread(self.stream.close)
        self._ring.clear()

    async def __aiter__(self):
        import sounddevice as sd

        last = monotonic()
        try:
            while True:
                if self._overflow or not self.stream.active or monotonic() - last > 1:
                    raise OSError("microphone stopped or overran")
                if self._ring:
                    at_s, pcm, pressed = self._ring.popleft()
                    last = monotonic()
                    yield MicFrame(at_s=at_s, pcm=pcm, pressed=pressed)
                else:
                    await asyncio.sleep(0.005)
        except sd.PortAudioError:
            raise OSError("microphone unavailable") from None


@dataclass
class _Buffer:
    chunk: AudioChunk
    offset: int = 0
    first_dac: float | None = None
    last_dac: float | None = None
    failed: bool = False


class Speaker:
    """One phrase buffer. Completion follows PortAudio's estimated DAC clock."""

    def __init__(
        self, sample_rate: int, device=None, *, reference: ReferenceEcho | None = None
    ):
        self.sample_rate = sample_rate
        self.device = device
        self.reference = reference
        self._active: _Buffer | None = None
        self._monitor: Monitor | None = None

    def set_monitor(self, monitor: Monitor):
        self._monitor = monitor

    def _fill(self, out, frames, timing, status):
        buf = self._active
        out[:] = bytes(len(out))
        if buf is None or buf.last_dac is not None:
            return
        if status.output_underflow and buf.offset:
            buf.failed = True
            return
        if buf.first_dac is None:
            buf.first_dac = timing.outputBufferDacTime
        data = buf.chunk.pcm[buf.offset : buf.offset + len(out)]
        out[: len(data)] = data
        buf.offset += len(data)
        if buf.offset == len(buf.chunk.pcm):
            buf.last_dac = timing.outputBufferDacTime + len(data) / (2 * self.sample_rate)

    async def __aenter__(self):
        import sounddevice as sd

        self.stream = await asyncio.to_thread(
            sd.RawOutputStream,
            device=self.device,
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            latency="low",
            callback=self._fill,
        )
        try:
            await asyncio.to_thread(self.stream.start)
        except BaseException:
            self.stream.close()
            raise
        return self

    async def __aexit__(self, *exc):
        self._active = None
        await asyncio.to_thread(self.stream.close)

    async def play(self, chunk: AudioChunk):
        if self._active or chunk.sample_rate != self.sample_rate:
            raise RuntimeError("speaker busy or incompatible sample rate")
        self._active = buf = _Buffer(chunk)
        cursor = 0
        async with asyncio.timeout(2 + len(chunk.pcm) / (2 * self.sample_rate)):
            while self._active is buf:
                if buf.failed or not self.stream.active:
                    raise OSError("speaker stopped or underrun")
                if buf.first_dac is not None:
                    now = self.stream.time
                    end = min(
                        buf.offset, 2 * int(max(0, now - buf.first_dac) * self.sample_rate)
                    )
                    if end > cursor:
                        pcm = chunk.pcm[cursor:end]
                        if self.reference:
                            self.reference.observe(pcm, self.sample_rate, monotonic())
                        if self._monitor:
                            self._monitor(chunk, pcm)
                        cursor = end
                    if buf.last_dac is not None and now >= buf.last_dac:
                        self._active = None
                        return
                await asyncio.sleep(0.01)
        raise asyncio.CancelledError

    async def stop(self, turn_id: str):
        if self._active and self._active.chunk.turn_id == turn_id:
            self._active = None
            await asyncio.to_thread(self.stream.abort)
            await asyncio.to_thread(self.stream.start)
