"""Opt-in browser smoke. Real server and model asset, no camera or audio device."""

import asyncio
import os
from pathlib import Path

import pytest

from numen.config import load_character
from numen.contracts import Event, LookAt
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime

pytestmark = pytest.mark.skipif(
    os.environ.get("NUMEN_TEST_BROWSER") != "1", reason="requires Playwright and WebKit"
)
ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("pack", "mode"),
    [
        ("radio_operator", "terminal"),
        ("oracle", "face"),
        ("oracle", "head"),
        ("mirror", "head"),
    ],
)
async def test_player(pack, mode):
    from playwright.async_api import async_playwright, expect

    from numen.cli import _display
    from numen.playback import Playback, VoiceHealth
    from numen.policy import Audience
    from numen.providers.audio import AudioChunk, FakeSink
    from numen.server import serve

    def event(key, kind, **payload):
        return Event(
            event_id=key, type=kind, session_id="display", character_id=pack, payload=payload
        )

    game = Runtime(
        load_character(ROOT / "characters" / pack),
        FakeLLM([LLMChunk(text="This is a test.")]),
        session_id="display",
    )

    class Synth:
        async def synthesize(self, s):
            yield AudioChunk(
                at_s=1,
                pcm=b"\x00\x20" * 160,
                sample_rate=16000,
                turn_id=s.turn_id,
                segment_id=s.segment_id,
            )

    class Sink(FakeSink):
        def set_monitor(self, callback):
            self.monitor = callback

        async def play(self, chunk):
            await super().play(chunk)
            while True:
                self.monitor(chunk, chunk.pcm)
                await asyncio.sleep(0.02)

    async with serve(game, mode, 0) as url, async_playwright() as pw:
        browser = await pw.webkit.launch()
        try:
            page = await browser.new_page(viewport={"width": 960, "height": 720})
            page.set_default_timeout(9000)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            await page.goto(url)
            await page.wait_for_selector(f'body[data-view="{mode}"][data-connection="live"]')
            if pack == "mirror":
                assert await page.locator("body").get_attribute("data-avatar") == "mirror"
            assert not await page.locator("#debug").is_visible()
            await _display(game, event("1", "text.input", text="hello"), Audience(), "test")
            expected = "This is a test."
            if pack == "mirror":
                # A single word introduces a guest, triggering an authored line.
                riddle = next(r for r in game._behavior.public_riddles if not r.names)
                expected = riddle.greeting.format(name="Hello") + " " + riddle.question
            await page.get_by_text(expected, exact=True).wait_for()
            await page.reload()
            await page.wait_for_selector('body[data-connection="live"]')
            assert not await page.locator("#caption").text_content()
            assert len(game.output.receipts) == 1
            sink = Sink()
            pump = asyncio.create_task(Playback(game, Synth(), sink, VoiceHealth()).run())
            try:
                await game.handle(event("2", "presence.entered", track_id="t", x=0.8, y=0.4))
                await game.handle(event("3", "text.input", text="speak"))
                await expect(page.locator("body")).to_have_attribute("data-status", "speaking")
                await page.keyboard.press("d")
                await page.locator("#debug").wait_for()
                await expect(page.locator("#debug")).to_contain_text("mouth   1.00")
                if mode == "head":
                    # The front-facing camera sees the player's left on its right.
                    target = game.state.attention
                    x = -target.x if pack == "mirror" else target.x
                    await expect(page.locator("#debug")).to_contain_text(
                        f"gaze   {x:.2f}   {target.y:.2f}"
                    )
                    if pack == "mirror":
                        game.output.presentation.focus_object(
                            LookAt(x=-0.7, y=-0.2, active=True)
                        )
                        await expect(page.locator("#debug")).to_contain_text(
                            "gaze   0.70   -0.20"
                        )
                await game.interrupt("cut")
                await expect(page.locator("body")).to_have_attribute("data-status", "idle")
                assert not await page.locator("#caption").text_content()
                assert len(sink.played) == 1
                await page.keyboard.press("1")
                await page.wait_for_selector('body[data-view="face"]')
                assert not errors
            finally:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            if mode == "head":
                await page.goto(url.split("#")[0] + "?demo=1&time=0&debug=1")
                await page.wait_for_selector('body[data-view="head"]')

                async def pose_at(t):
                    await page.evaluate("(t)=>window.seekDemo(t)", t)
                    return await page.locator("#debug").text_content()

                initial = await pose_at(1.7)
                assert "-0.83" in initial
                assert "speaking" in await pose_at(5.2)
                assert "mouth   0.00" in await pose_at(7.5)
                assert initial == await pose_at(1.7)
        finally:
            await browser.close()


async def test_inspector():
    from playwright.async_api import async_playwright

    from numen.lab import Case, fixture, turn
    from numen.server import inspect_runtime

    runtime = Runtime(fixture(), FakeLLM([LLMChunk(text="Ready.")]), session_id="lab")
    async with inspect_runtime(runtime, 0) as url, async_playwright() as driver:
        browser = await driver.webkit.launch()
        page = await browser.new_page(viewport={"width": 1400, "height": 800})
        await page.goto(url)
        await page.locator("#connection.live").wait_for(timeout=5000)
        await turn(runtime, Case("demo", "Ау?"), "first")
        await page.locator("#events td", has_text="text.input").wait_for(timeout=5000)
        assert "Ау?" not in await page.locator("body").inner_text()
        await page.set_viewport_size({"width": 390, "height": 800})
        assert await page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        await browser.close()
