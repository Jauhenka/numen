"""Play the mirror pack without a model, network, database or input devices."""

import argparse
import asyncio
from pathlib import Path
from uuid import uuid4

from numen.config import load_character
from numen.contracts import DeliveryAck, Event
from numen.objects import Detection
from numen.providers.llm import FakeLLM, LLMChunk
from numen.runtime import Runtime


async def play(folder: Path, scene, interactive):
    pack = load_character(folder)
    english = pack.language == "en"
    mirror = "Mirror" if english else "Зеркало"
    guest = "Guest" if english else "Гость"
    fallback = "Tell me your name, traveller." if english else "Назови своё имя, путник."
    # Free-form guesses get a hint. Exact solutions are handled by the pack.
    game = Runtime(
        pack,
        FakeLLM([LLMChunk(text=fallback)], capture=False),
        session_id="sample",
    )
    game.camera_status = "active"  # Inject a synthetic detection without opening a camera.
    game.riddles.opening_due = True

    async def step(kind, **payload):
        await game.handle(
            Event(
                event_id=str(uuid4()),
                character_id=pack.id,
                session_id="sample",
                type=kind,
                payload=payload,
            )
        )
        async for action in game.actions():
            if action.type != "speech.segment":
                continue
            segment = action.payload
            print(f"{mirror} [{segment.emotion}] › {segment.text}", flush=True)
            # The next answer counts only after the question reached the terminal.
            await game.output.ack(
                DeliveryAck(
                    turn_id=action.turn_id,
                    action_id=action.action_id,
                    status="segment.completed",
                )
            )

    await step("tick")
    lines = iter(scene)
    while True:
        try:
            line = input(f"{guest} › ").strip() if interactive else next(lines)
        except (EOFError, StopIteration):
            return
        if line == "/quit":
            return
        if not line:
            continue
        if not interactive:
            print(f"{guest} › {line}")
        if line == "/cat":
            print(
                "A cat peeks into the mirror. It can startle the mirror again in 15 seconds."
                if english
                else "Кот заглянул в зеркало. Повторная реакция возможна через 15 секунд."
            )
            game.observe_objects([Detection(label="cat", x=0, y=0, confidence=0.95)])
            await step("tick")
            game.observe_objects([])
        else:
            await step("text.input", text=line)


def main(folder: Path, scene):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="type your own answers and /cat")
    asyncio.run(play(folder, scene, parser.parse_args().play))
