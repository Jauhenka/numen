"""Synthetic Russian audio in, first synthesized buffer out. No audio devices."""

from .providers.audio import Piper, SpeechFrame, VoicedSegment, Whisper


class AudioFixture:
    def __init__(self, folder):
        self.stt = Whisper(folder / "sherpa-onnx-whisper-tiny", "ru")
        self.tts = Piper(folder / "vits-piper-ru_RU-dmitri-medium")

    async def first_chunk(self, text):
        segment = VoicedSegment(
            text=text, voice_id="lab", turn_id="lab", segment_id="sample", at_s=0
        )
        return await anext(self.tts.synthesize(segment))

    async def prepare(self):
        import numpy as np

        chunk = await self.first_chunk("Как тебя зовут и где ты живёшь?")
        samples = np.frombuffer(chunk.pcm, dtype="<i2")
        pcm = (
            np.interp(
                np.arange(0, len(samples), chunk.sample_rate / 16000),
                np.arange(len(samples)),
                samples,
            )
            .astype("<i2")
            .tobytes()
        )
        self.pcm = pcm + bytes(-len(pcm) % 640)

    async def frames(self):
        for i in range(0, len(self.pcm), 640):
            yield SpeechFrame(
                utterance_id="lab",
                at_s=i / 32000,
                pcm=self.pcm[i : i + 640],
                final=i + 640 == len(self.pcm),
            )

    async def recognize(self):
        async for transcript in self.stt.transcribe(self.frames()):
            if transcript.final and transcript.text.strip():
                return transcript.text
        raise RuntimeError("empty synthetic transcript")
