"""One presentation owner. Playback never runs on the cognitive writer."""

import asyncio
from collections import deque
from dataclasses import dataclass
from typing import Literal

from .contracts import ActionEnvelope, DeliveryAck
from .providers.audio import (
    AudioChunk,
    AudioSink,
    MouthTiming,
    SpeechSynthesizer,
    VoicedSegment,
)
from .runtime import Runtime


@dataclass
class VoiceHealth:
    microphone: str = "ready"
    stt: str = "ready"
    tts: str = "ready"
    speaker: str = "ready"
    model: str = "ready"
    echo_frames: int = 0
    dropped: int = 0
    text_fallback: bool = False


class Playback:
    def __init__(
        self, runtime: Runtime, tts: SpeechSynthesizer, sink: AudioSink, health: VoiceHealth
    ):
        self.runtime = runtime
        self.tts = tts
        self.sink = sink
        self.health = health
        self.mouth: deque[MouthTiming] = deque(maxlen=128)
        self.idle = asyncio.Event()
        self.active = False
        self.last_sound = -float("inf")
        self._workers: set[asyncio.Task] = set()
        self._monitor = getattr(sink, "set_monitor", None)
        if self._monitor:
            self._monitor(self._level)

    def _level(self, chunk: AudioChunk, pcm: bytes):
        samples = memoryview(pcm).cast("h")
        amplitude = sum(abs(v) for v in samples) / max(1, len(samples))
        self.last_sound = self.runtime.clock()
        openness = min(1, amplitude / 4000)
        if screen := self.runtime.output.presentation:
            screen.level(chunk.turn_id, chunk.segment_id, openness)
        self.mouth.append(
            MouthTiming(
                turn_id=chunk.turn_id,
                segment_id=chunk.segment_id,
                at_s=self.last_sound,
                openness=openness,
            )
        )

    async def run(self):
        while True:
            await self.runtime.output.ready.wait()
            self.idle.clear()
            async for action in self.runtime.actions():
                if action.type == "speech.segment":
                    await self._deliver(action)
                # Cancellation is handled through the same coordinator's revocation
                # signal while playback is blocked.
            self.idle.set()

    async def _deliver(self, action: ActionEnvelope):
        output = self.runtime.output
        revoked = output.cancellation(action)
        segment = VoicedSegment(
            **action.payload.model_dump(),
            turn_id=action.turn_id,
            segment_id=action.action_id,
            at_s=self.runtime.clock(),
        )
        end = None
        started = False
        stage: Literal["tts", "speaker"] = "tts"

        async def report(status):
            await output.ack(
                DeliveryAck(
                    turn_id=action.turn_id,
                    action_id=action.action_id,
                    status=status,
                    delivered_end=None if status == "segment.completed" else end,
                )
            )

        async def render() -> bool:
            nonlocal end, started, stage
            stream = self.tts.synthesize(segment)
            try:
                async for chunk in stream:
                    if revoked.is_set():
                        return False
                    if (chunk.turn_id, chunk.segment_id) != (
                        segment.turn_id,
                        segment.segment_id,
                    ):
                        raise ValueError("stale audio identity")
                    if chunk.delivered_end is not None and not (
                        end or 0
                    ) <= chunk.delivered_end <= len(segment.text):
                        raise ValueError("invalid audio alignment")
                    stage = "speaker"
                    if not started:
                        started = True
                        await report("segment.started")
                    if not self._monitor:
                        self._level(chunk, chunk.pcm)
                    await self.sink.play(chunk)
                    if revoked.is_set():
                        return False
                    self.last_sound = self.runtime.clock()
                    if chunk.delivered_end is not None:
                        end = chunk.delivered_end
                        await report("segment.started")
                    stage = "tts"
                if not started or end is not None and end != len(segment.text):
                    raise ValueError("incomplete audio")
                return True
            finally:
                if close := getattr(stream, "aclose", None):
                    await close()

        def retire(task):
            self._workers.discard(task)
            if not task.cancelled():
                task.exception()

        complete = False
        self.active = True
        watch = asyncio.create_task(revoked.wait())
        worker = None
        try:
            if len(self._workers) >= 2:
                raise RuntimeError("speech provider busy")
            worker = asyncio.create_task(render())
            self._workers.add(worker)
            worker.add_done_callback(retire)
            done, _ = await asyncio.wait(
                (worker, watch), timeout=45, return_when=asyncio.FIRST_COMPLETED
            )
            # The worker can finish before a stop wakes this supervisor.
            if worker in done and not worker.cancelled() and not worker.exception():
                complete = worker.result()
            elif not revoked.is_set():
                if worker not in done:
                    raise TimeoutError
                raise RuntimeError("audio worker aborted")
        except Exception:  # noqa: BLE001 - provider details may contain private text
            setattr(self.health, stage, "failed")
            self.health.text_fallback = True
            await self.runtime.interrupt("speech output failure")
        finally:
            watch.cancel()
            if not complete:
                revoked.set()
                if worker and not worker.done():
                    worker.cancel()
            self.active = False
            self.mouth.append(
                MouthTiming(
                    turn_id=action.turn_id,
                    segment_id=action.action_id,
                    at_s=self.runtime.clock(),
                    openness=0,
                )
            )
            if not complete:
                if not started:
                    end = 0
                try:
                    await self.sink.stop(action.turn_id)
                except Exception:  # noqa: BLE001 - fail closed on device loss
                    self.health.speaker = "failed"
                    self.health.text_fallback = True
            await report("segment.completed" if complete else "segment.cancelled")
