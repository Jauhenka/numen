"""Opt-in macOS playback checks using silence. Never open a camera or microphone."""

import asyncio
import os
import sys
import time
from time import monotonic

import pytest

from numen.providers.audio import AudioChunk

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or os.getenv("NUMEN_TEST_MAC_OUTPUT") != "1",
    reason="requires the Mac output device",
)


def silence(turn):
    return AudioChunk(
        turn_id=turn, segment_id="greeting", pcm=bytes(48000), sample_rate=24000, at_s=0
    )


async def test_mac_mirror_plays_whole_buffer_during_python_pause():
    from numen.providers.mac_audio import MacSpeaker

    heard = bytearray()
    async with MacSpeaker(24000) as sink:
        sink.set_monitor(lambda chunk, data: heard.extend(data))
        clip = silence("one")
        start = monotonic()
        task = asyncio.create_task(sink.play(clip))
        await asyncio.sleep(0.25)
        assert 0 < len(heard) < len(clip.pcm)
        # Stall Python beyond the duration of several device callbacks.
        before = sink._position()
        time.sleep(0.15)  # noqa: ASYNC251 - deliberate event loop stall
        assert sink._position() - before >= 4800  # at least 100 ms of mono PCM16
        await task
        assert monotonic() - start >= 0.95
        assert heard == clip.pcm


async def test_mac_mirror_stop_cannot_finish_the_next_segment():
    from numen.providers.mac_audio import MacSpeaker

    async with MacSpeaker(24000) as sink:
        first = asyncio.create_task(sink.play(silence("one")))
        await asyncio.sleep(0.15)
        await sink.stop("unrelated")
        assert not first.done()
        await sink.stop("one")
        with pytest.raises(asyncio.CancelledError):
            await first
        start = monotonic()
        await sink.play(silence("two"))
        assert monotonic() - start >= 0.95
