"""Local terminal adapter for the deterministic P0 profile."""

import argparse
import asyncio
import sys
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from .config import CharacterDefinition, load_character
from .contracts import Event
from .providers.llm import FakeLLM, LLMChunk
from .runtime import Runtime


async def _run(character: CharacterDefinition) -> None:
    lines = (character.persona.opening, *character.mock_replies)
    provider = FakeLLM(*([LLMChunk(text=line)] for line in lines), capture=False)
    runtime = Runtime(character, provider, session_id="local")
    interactive = sys.stdin.isatty()
    if interactive:
        print(f"{character.display_name} (scripted mock) · /quit to exit")
    while True:
        try:
            line = input("> " if interactive else "").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if not line:
            continue
        try:
            event = Event(
                event_id=str(uuid4()),
                character_id=character.id,
                session_id=runtime.state.session_id,
                type="text.input",
                payload={"text": line},
            )
        except ValidationError:
            print("Expected 1–4096 characters.", file=sys.stderr)
            continue
        result = await runtime.handle(event)
        if result.status == "rejected":
            print("Rejected invalid response.", file=sys.stderr)
        async for action in runtime.actions():
            print(f"{character.display_name}> {action.payload.text}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(prog="numen")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate-character", help="validate a pack directory")
    check.add_argument("character", type=Path)
    run = commands.add_parser("run", help="start a scripted text session")
    run.add_argument("--character", type=Path, required=True)
    run.add_argument("--profile", choices=["mock"], default="mock")
    run.add_argument("--input", choices=["text"], default="text")
    args = parser.parse_args()
    try:
        character = load_character(args.character)
        if args.command == "validate-character":
            print(f"Valid character: {character.id}")
        else:
            asyncio.run(_run(character))
    except (OSError, ValueError) as exc:
        # Validators may quote untrusted YAML keys, including terminal escapes.
        print(f"numen: {str(exc)!r}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
    return 0
