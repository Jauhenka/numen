"""Voice-only adapter. Only semantic starts, endpoints and final words reach LangGraph."""

import asyncio
from collections import deque
from collections.abc import AsyncIterable, Callable
from typing import Literal
from uuid import uuid4

from .contracts import Event
from .playback import Playback, VoiceHealth
from .policy import Audience
from .providers.audio import (
    AudioSink,
    MicFrame,
    SpeechFrame,
    SpeechRecognizer,
    SpeechSynthesizer,
    Transcript,
)
from .runtime import Runtime


class VoiceSession:
    def __init__(
        self,
        runtime: Runtime,
        recognizer: SpeechRecognizer,
        tts: SpeechSynthesizer,
        sink: AudioSink,
        *,
        vad: Callable[[MicFrame], bool],
        echo: Callable[[MicFrame], bool] | None = None,
        mode: Literal["half", "duplex", "ptt"] = "half",
        endpoint_ms: int = 440,
        onset_ms: int = 100,
        audience: Audience | None = None,
        notify: Callable[[str], None] | None = None,
    ):
        if (
            mode not in {"half", "duplex", "ptt"}
            or not 100 <= endpoint_ms <= 2000
            or not 40 <= onset_ms <= 500
        ):
            raise ValueError("invalid voice settings")
        self.runtime = runtime
        self.recognizer = recognizer
        self.sink = sink
        self.health = VoiceHealth()
        self.playback = Playback(runtime, tts, sink, self.health)
        self.mouth = self.playback.mouth
        self.vad = vad
        self.echo = echo
        self.mode = mode
        self.endpoint_frames = (endpoint_ms + 19) // 20
        self.onset_frames = (onset_ms + 19) // 20
        self.audience = audience or Audience()
        self.notify = notify
        self.recognition_timeout = 5.0
        self._utterance = None
        self._start_id = None
        self._authority_epoch = runtime.interruption_epoch
        self._readers: set[asyncio.Task] = set()

    async def __aenter__(self):
        self._pump = asyncio.create_task(self.playback.run())
        return self

    async def __aexit__(self, *exc):
        await self.runtime.interrupt("voice stopped")
        for task in self._readers:
            task.cancel()
        await asyncio.gather(*self._readers, return_exceptions=True)
        await self._end()
        await self.flush()
        self._pump.cancel()
        await asyncio.gather(self._pump, return_exceptions=True)

    async def flush(self):
        """Wait for submitted turns, recognition and audio delivery."""
        await asyncio.gather(*self._readers)
        self.playback.idle.clear()
        self.runtime.output.ready.set()
        idle = asyncio.create_task(self.playback.idle.wait())
        try:
            await asyncio.wait((idle, self._pump), return_when=asyncio.FIRST_COMPLETED)
            if self._pump.done():
                self._pump.result()
        finally:
            idle.cancel()

    async def begin(self, utterance_id: str):
        # Never reassert old permissions after an external scene change.
        await self.runtime.refresh_privacy()
        if self.runtime.interruption_epoch != self._authority_epoch:
            self.audience = Audience()
        self._utterance = utterance_id
        self._start_id = str(uuid4())
        event = Event(
            event_id=self._start_id,
            type="speech.started",
            session_id=self.runtime.scope.session_id,
            character_id=self.runtime.scope.character_id,
            payload={},
        )
        await self.runtime.handle(event, audience=self.audience)
        self._authority_epoch = self.runtime.speech_epoch(event.event_id)

    async def _end(self):
        self._utterance = None
        if self._start_id:
            await self.runtime.finish_speech(self._start_id)

    async def transcript(self, item: Transcript):
        if not item.final or item.utterance_id != self._utterance:
            return
        start_id = self._start_id
        self._utterance = None
        try:
            result = await self.runtime.finish_speech(start_id, item.text)
        except (RuntimeError, BufferError):
            self.health.model = "failed"
            self.health.text_fallback = True
            await self.runtime.finish_speech(start_id)
            return
        if result:
            self.health.model = "rejected" if result.status == "rejected" else "ready"
            if self.notify and result.status == "rejected":
                self.notify("Voice response rejected.")

    async def _recognize(self, uid: str, queue: asyncio.Queue[SpeechFrame]):
        deadline = asyncio.timeout(15 + self.recognition_timeout)

        async def stream():
            while True:
                packet = await queue.get()
                if packet.final:
                    deadline.reschedule(
                        asyncio.get_running_loop().time() + self.recognition_timeout
                    )
                yield packet
                if packet.final:
                    return

        try:
            async with deadline:
                async for item in self.recognizer.transcribe(stream()):
                    if uid != self._utterance:
                        return
                    if item.utterance_id == uid and item.final:
                        break
                else:
                    item = None
        except (Exception, asyncio.CancelledError) as exc:
            # Distinguish shutdown from a provider aborting its own stream.
            if isinstance(exc, asyncio.CancelledError) and asyncio.current_task().cancelling():
                raise
            self.health.stt = "failed"
            self.health.text_fallback = True
        else:
            if item is not None:
                await self.transcript(item)
                return
        if uid == self._utterance:
            await self._end()

    async def listen(self, frames: AsyncIterable[MicFrame]):
        """Bounded pre-roll, sustained onset, silence endpoint and 15 s hard limit."""
        lead = deque(maxlen=self.onset_frames + 6)
        voiced = silent = duration = 0
        dropping = False
        silence_limit = 1 if self.mode == "ptt" else self.endpoint_frames
        queue = None
        try:
            async for frame in frames:
                if self.health.text_fallback:
                    break
                if self.mode == "half" and (
                    self.playback.active or frame.at_s - self.playback.last_sound < 0.25
                ):
                    lead.clear()
                    voiced = 0
                    continue
                if self.mode == "duplex" and self.echo and self.echo(frame):
                    self.health.echo_frames += 1
                    frame = MicFrame(at_s=frame.at_s, pcm=bytes(640))
                speech = frame.pressed if self.mode == "ptt" else self.vad(frame)
                if dropping:
                    silent = 0 if speech else silent + 1
                    dropping = silent < silence_limit
                    continue
                if queue is None:
                    if self.mode != "ptt":
                        lead.append(frame)
                    voiced = voiced + 1 if speech else 0
                    if voiced < (1 if self.mode == "ptt" else self.onset_frames):
                        continue
                    if len(self._readers) >= 2:
                        # Capacity limits recognition, never barge-in.
                        await self.runtime.interrupt("recognition busy")
                        await self._end()
                        self.health.dropped += 1
                        lead.clear()
                        dropping = True
                        voiced = silent = 0
                        continue
                    uid = str(uuid4())
                    await self.begin(uid)
                    queue = asyncio.Queue(maxsize=128)
                    reader = asyncio.create_task(self._recognize(uid, queue))
                    self._readers.add(reader)
                    reader.add_done_callback(self._readers.discard)
                    for previous in list(lead)[:-1]:
                        queue.put_nowait(SpeechFrame(**previous.model_dump(), utterance_id=uid))
                    lead.clear()
                    duration = voiced = silent = 0
                if self.mode == "ptt" and not frame.pressed:
                    frame = MicFrame(at_s=frame.at_s, pcm=bytes(640))
                duration += 1
                silent = 0 if speech else silent + 1
                final = duration >= 750 or silent >= silence_limit
                queue.put_nowait(
                    SpeechFrame(**frame.model_dump(), utterance_id=uid, final=final)
                )
                if final:
                    queue = None
                await asyncio.sleep(0)
        except (OSError, asyncio.QueueFull):
            self.health.microphone = "failed"
            self.health.text_fallback = True
            self.health.dropped += 1
        if queue is not None or self.health.text_fallback:
            await self.runtime.interrupt("input ended")
            for reader in self._readers:
                reader.cancel()
            await asyncio.gather(*self._readers, return_exceptions=True)
            await self._end()
