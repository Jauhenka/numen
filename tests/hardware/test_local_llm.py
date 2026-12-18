"""Opt in with NUMEN_TEST_LOCAL_LLM=1 and an already provisioned loopback server."""

import asyncio
import os
from contextlib import aclosing
from pathlib import Path
from time import monotonic

import pytest

from numen.config import load_character
from numen.contracts import DeliveryAck, Event
from numen.providers.llm import LLMRequest, LocalLLM, Message
from numen.runtime import Runtime


@pytest.mark.skipif(
    os.getenv("NUMEN_TEST_LOCAL_LLM") != "1", reason="requires local model opt-in"
)
async def test_local_llm():
    provider = LocalLLM(
        base_url=os.getenv("NUMEN_BASE_URL", "http://127.0.0.1:8080/v1"),
        model=os.getenv("NUMEN_MODEL", "default_model"),
        timeout_s=120,
    )
    character = load_character(Path(__file__).resolve().parents[2] / "characters/oracle")
    game = Runtime(character, provider, session_id="smoke")
    for number in range(3):
        if number == 2:
            request = LLMRequest(
                run_id="test",
                turn_id="cancel",
                character_id="oracle",
                allowed_actions=("speak",),
                max_output_tokens=512,
                messages=(
                    Message(role="user", content="Count from one to one hundred in words."),
                ),
            )
            async with aclosing(provider.stream(request)) as stream:
                assert (await anext(stream)).text
                assert (await anext(stream)).text
                start = monotonic()
            print("client close ms", (monotonic() - start) * 1000)
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
        event = Event(
            event_id=str(number),
            session_id="smoke",
            character_id="oracle",
            type="text.input",
            payload={"text": "Кто ты? Ответь кратко одним предложением."},
        )
        start = monotonic()
        result = await asyncio.wait_for(game.handle(event), 125)
        elapsed = monotonic() - start
        assert result.status == "proposed"
        assert game.timings.segment_ms and game.timings.ttft_ms is not None
        async for action in game.actions():
            assert action.type == "speech.segment" and action.payload.text
            await game.output.ack(
                DeliveryAck(
                    turn_id=action.turn_id,
                    action_id=action.action_id,
                    status="segment.completed",
                )
            )
        print(
            "turn",
            number,
            game.timings,
            "turn s",
            elapsed,
            "usage",
            provider.usage,
            "completion tokens/turn s",
            provider.usage[1] / elapsed if provider.usage else None,
        )
