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

SCENE = (
    "Меня зовут Маша",
    "/cat",
    "Повтори загадку",
    "Эхо",
    "Меня зовут Маша",
    "Меня зовут Миша",
    "Тень",
    "Меня зовут Алиса",
    "Мороз",
    "Меня зовут Леонид",
    "Останемся стоять",
    "Меня зовут Евген",
    "Параша не хлебница",
)


async def play(interactive):
    pack = load_character(Path(__file__).parent)
    # Free-form guesses get a hint. Exact solutions are handled by the pack.
    game = Runtime(
        pack,
        FakeLLM([LLMChunk(text="Назови своё имя, путник.")], capture=False),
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
            print(f"Зеркало [{segment.emotion}] › {segment.text}", flush=True)
            # The next answer counts only after the question reached the terminal.
            await game.output.ack(
                DeliveryAck(
                    turn_id=action.turn_id,
                    action_id=action.action_id,
                    status="segment.completed",
                )
            )

    await step("tick")
    lines = iter(SCENE)
    while True:
        try:
            line = input("Гость › ").strip() if interactive else next(lines)
        except (EOFError, StopIteration):
            return
        if line == "/quit":
            return
        if not line:
            continue
        if not interactive:
            print(f"Гость › {line}")
        if line == "/cat":
            print("Кот заглянул в зеркало. Повторная реакция возможна через 15 секунд.")
            game.observe_objects([Detection(label="cat", x=0, y=0, confidence=0.95)])
            await step("tick")
            game.observe_objects([])
        else:
            await step("text.input", text=line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--play", action="store_true", help="type your own answers and /cat")
    asyncio.run(play(parser.parse_args().play))
