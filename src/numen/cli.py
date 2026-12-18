"""Local text adapter and organizer-only session operations."""

import argparse
import asyncio
import json
import sqlite3
import sys
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from .config import CharacterDefinition, load_character
from .contracts import DeliveryAck, Event
from .memory import MemoryRepository
from .policy import Audience
from .providers.llm import FakeLLM, LLMChunk, LocalLLM
from .replay import replay
from .runtime import Runtime


async def _run(character: CharacterDefinition, args: argparse.Namespace) -> None:
    if args.command == "run" and args.profile == "local":
        provider = LocalLLM(
            model=args.model,
            base_url=args.base_url,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
            prompt_bytes=args.prompt_bytes,
        )
    else:
        lines = (character.persona.opening, *character.mock_replies)
        provider = FakeLLM(*([LLMChunk(text=line)] for line in lines), capture=False)
    if args.command == "replay":
        await replay(args.file, character, provider, args.session, args.db)
        return
    audience = Audience()
    if args.player:
        audience = Audience(
            known_ids=(args.player,),
            verified_roles={args.player: args.faction},
            unknown_present=False,
            speaker_id=args.player,
        )
    async with Runtime.open(
        character, provider, session_id=args.session, db_path=args.db
    ) as runtime:
        await _terminal(runtime, audience, character.display_name, args)


async def _display(runtime: Runtime, event: Event, audience: Audience, name: str):
    task = asyncio.create_task(runtime.handle(event, audience=audience))
    task.add_done_callback(lambda _: runtime.output.ready.set())
    prefix = f"{name}> "
    try:
        while True:
            await runtime.output.ready.wait()
            async for action in runtime.actions():
                if action.type == "speech.segment":
                    print(prefix + action.payload.text, end="", flush=True)
                    prefix = " "
                    await runtime.output.ack(
                        DeliveryAck(
                            turn_id=action.turn_id,
                            action_id=action.action_id,
                            status="segment.completed",
                        )
                    )
            if task.done():
                return await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if prefix == " ":
            print(flush=True)


async def _terminal(
    runtime: Runtime, audience: Audience, name: str, args: argparse.Namespace
) -> None:
    interactive = sys.stdin.isatty()
    if interactive:
        print(f"{name} ({args.profile}) · /quit to exit")
    while True:
        try:
            line = input("> " if interactive else "").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if not line:
            continue
        remember = line.split(maxsplit=1)[0] == "/remember"
        if remember:
            if not runtime.memory or not audience.speaker_id:
                print("/remember requires --db and --player", file=sys.stderr)
                continue
            line = line.removeprefix("/remember").strip()
        try:
            event = Event(
                event_id=str(uuid4()),
                character_id=runtime.state.character_id,
                session_id=runtime.state.session_id,
                type="text.input",
                payload={"text": line, "remember": remember},
            )
        except ValidationError:
            print("Expected 1–4096 characters.", file=sys.stderr)
            continue
        result = await _display(runtime, event, audience, name)
        if args.timings:
            print(json.dumps(asdict(runtime.timings)), file=sys.stderr)
        if result.status == "rejected":
            print("Rejected invalid response.", file=sys.stderr)


def _session(args: argparse.Namespace) -> None:
    if not args.db.is_file():
        raise ValueError("session database does not exist")
    with MemoryRepository(args.db) as repo:
        if args.operation == "export":
            print(json.dumps(repo.export(args.session), ensure_ascii=False, indent=2))
        elif args.operation == "delete-subject":
            repo.delete_subject(args.session, args.player)
        else:
            repo.reset(args.session)


def main() -> int:
    parser = argparse.ArgumentParser(prog="numen")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("validate-character", help="validate a pack directory")
    check.add_argument("character", type=Path)
    run = commands.add_parser("run", help="start a text session")
    run.add_argument("--character", type=Path, required=True)
    run.add_argument("--profile", choices=["mock", "local"], default="mock")
    run.add_argument("--model", default="default_model")
    run.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    run.add_argument("--thinking", action="store_true")
    run.add_argument("--max-tokens", type=int, default=1024)
    run.add_argument("--prompt-bytes", type=int, default=8192)
    run.add_argument("--timings", action="store_true")
    run.add_argument("--input", choices=["text"], default="text")
    run.add_argument("--db", type=Path, help="enable local durable storage")
    run.add_argument("--session", default="local")
    run.add_argument("--player", help="organizer-verified sole listener and speaker")
    run.add_argument(
        "--faction", action="append", default=[], help="verified membership (repeatable)"
    )
    playback = commands.add_parser("replay", help="run a trusted semantic JSONL fixture")
    playback.add_argument("file", type=Path)
    playback.add_argument("--character", type=Path, required=True)
    playback.add_argument("--db", type=Path)
    playback.add_argument("--session", default="replay")
    session = commands.add_parser("session", help="local organizer operations")
    operations = session.add_subparsers(dest="operation", required=True)
    for operation in ("export", "reset", "delete", "delete-subject"):
        sub = operations.add_parser(operation)
        sub.add_argument("--db", type=Path, required=True)
        sub.add_argument("--session", required=True)
        if operation == "delete-subject":
            sub.add_argument("--player", required=True)
    args = parser.parse_args()
    try:
        if args.command == "session":
            _session(args)
        elif args.command == "validate-character":
            print(f"Valid character: {load_character(args.character).id}")
        else:
            if args.command == "run" and args.faction and not args.player:
                parser.error("--faction requires --player")
            asyncio.run(_run(load_character(args.character), args))
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        print(f"numen: {str(exc)!r}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
    return 0
