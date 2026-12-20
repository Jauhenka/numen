"""Schedule complete mirror lines in Core Audio, outside Python's real-time path."""

import asyncio
from threading import Event
from time import monotonic

from .audio import AudioChunk, Monitor, ReferenceEcho


class MacSpeaker:
    def __init__(self, sample_rate: int, *, reference: ReferenceEcho | None = None):
        self.sample_rate = sample_rate
        self.reference = reference
        self._monitor: Monitor | None = None
        self._active: tuple[str, Event] | None = None

    def set_monitor(self, monitor: Monitor):
        self._monitor = monitor

    async def __aenter__(self):
        import AVFoundation as av
        import objc

        try:
            self._start(av)
        except objc.error as exc:
            raise OSError("unable to open Mac audio output") from exc
        return self

    def _start(self, av):
        self.engine = av.AVAudioEngine.alloc().init()
        self.player = av.AVAudioPlayerNode.alloc().init()
        self.format = av.AVAudioFormat.alloc().initStandardFormatWithSampleRate_channels_(
            self.sample_rate, 1
        )
        self.engine.attachNode_(self.player)
        self.engine.connect_to_format_(self.player, self.engine.mainMixerNode(), self.format)
        success, _ = self.engine.startAndReturnError_(None)
        if not success:
            raise OSError("unable to start Mac audio output")

    async def __aexit__(self, *exc):
        self._active = None
        self.player.stop()
        self.engine.stop()

    def _schedule(self, chunk, done):
        import AVFoundation as av
        import numpy as np

        frames = len(chunk.pcm) // 2
        buffer = av.AVAudioPCMBuffer.alloc().initWithPCMFormat_frameCapacity_(
            self.format, frames
        )
        buffer.setFrameLength_(frames)
        target = np.frombuffer(buffer.floatChannelData()[0].as_buffer(frames), np.float32)
        np.divide(np.frombuffer(chunk.pcm, "<i2"), 32768.0, out=target)
        self.player.scheduleBuffer_atTime_options_completionCallbackType_completionHandler_(
            buffer, None, 0, av.AVAudioPlayerNodeCompletionDataPlayedBack, lambda _: done.set()
        )
        self.player.play()

    def _position(self):
        import objc

        with objc.autorelease_pool():
            rendered = self.player.lastRenderTime()
            position = self.player.playerTimeForNodeTime_(rendered) if rendered else None
            if not position:
                return 0
            latency = int(self.player.outputPresentationLatency() * self.sample_rate)
            return 2 * max(0, position.sampleTime() - latency)

    async def play(self, chunk: AudioChunk):
        if self._active or chunk.sample_rate != self.sample_rate:
            raise RuntimeError("speaker busy or incompatible sample rate")
        # Stopping a node can also trigger its completion handler. Each play
        # owns its event so a delayed callback cannot acknowledge another line.
        done = Event()
        self._active = active = (chunk.turn_id, done)
        cursor = 0
        try:
            self._schedule(chunk, done)
            async with asyncio.timeout(2 + len(chunk.pcm) / (2 * self.sample_rate)):
                while self._active is active:
                    if not self.engine.isRunning() or not self.player.isPlaying():
                        raise OSError("Mac audio output interrupted")
                    finished = done.is_set()
                    end = len(chunk.pcm) if finished else min(len(chunk.pcm), self._position())
                    if end > cursor:
                        pcm = chunk.pcm[cursor:end]
                        if self.reference:
                            self.reference.observe(pcm, self.sample_rate, monotonic())
                        if self._monitor:
                            self._monitor(chunk, pcm)
                        cursor = end
                    if finished:
                        return
                    await asyncio.sleep(0.01)
            raise asyncio.CancelledError
        finally:
            if self._active is active:
                await self.stop(chunk.turn_id)

    async def stop(self, turn_id: str):
        if self._active and self._active[0] == turn_id:
            self._active = None
            self.player.stop()
