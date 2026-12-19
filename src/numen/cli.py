"""Local text and voice adapters and organizer-only session operations."""

import argparse
import asyncio
import json
import sqlite3
import sys
from contextlib import AsyncExitStack
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from . import vision_cli
from .cast import YEAR_MINUTES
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
    if args.input == "voice" and args.language:
        character = character.model_copy(update={"language": args.language})
    if args.check_in:
        args.check_in_token = await vision_cli.identity_command(args)
    audience = Audience()
    if args.player:
        audience = Audience(
            known_ids=(args.player,),
            verified_roles={args.player: args.faction},
            unknown_present=False,
            speaker_id=args.player,
        )
    async with (
        Runtime.open(character, provider, session_id=args.session, db_path=args.db) as runtime,
        AsyncExitStack() as screens,
        vision_cli.camera_session(runtime, args),
    ):
        if args.present:
            try:
                from .server import serve
            except ImportError:
                raise RuntimeError("install the presentation extra") from None
            url = await screens.enter_async_context(serve(runtime, args.present, args.port))
            print(f"Player screen · {url}", file=sys.stderr, flush=True)
            if args.open_screen:
                import webbrowser

                await asyncio.to_thread(webbrowser.open_new_tab, url)
        if args.input == "voice":
            await _voice(runtime, character, args)
            print("Voice unavailable · text fallback", file=sys.stderr)
        await _terminal(runtime, audience, character.display_name, args)


async def _typed_voice_turn(runtime, text):
    """Let the voice playback loop deliver a correction from the operator."""
    try:
        await runtime.handle(
            Event(
                event_id=str(uuid4()),
                session_id=runtime.scope.session_id,
                character_id=runtime.scope.character_id,
                type="text.input",
                payload={"text": text},
            )
        )
    except (ValueError, RuntimeError, BufferError):
        print("Не удалось передать реплику. Повторите её.", file=sys.stderr)


async def _voice(runtime: Runtime, character: CharacterDefinition, args: argparse.Namespace):
    from .providers.audio import Microphone, Piper, ReferenceEcho, Speaker, WebRTCVAD, Whisper
    from .voice import VoiceSession

    language = character.language
    name = (
        "en_US-ljspeech-medium"
        if language == "en"
        else {"beacon_07": "ru_RU-denis-medium"}.get(
            character.presentation.voice_id, "ru_RU-dmitri-medium"
        )
    )
    folder = args.piper_voice or args.audio_models / ("vits-piper-" + name)
    async with AsyncExitStack() as devices:
        try:
            if args.voice_mode == "ptt" and not sys.stdin.isatty():
                raise OSError("push-to-talk requires a terminal")
            recognizer = Whisper(args.audio_models / "sherpa-onnx-whisper-tiny", language)
            tts = Piper(folder, args.speed)
            vad = WebRTCVAD(args.vad)
            echo = ReferenceEcho(args.echo_threshold) if args.voice_mode == "duplex" else None
            sink = await devices.enter_async_context(Speaker(tts.sample_rate, reference=echo))
            mic = await devices.enter_async_context(Microphone())
        except Exception as exc:  # noqa: BLE001 - startup includes native device errors
            print(
                f"Audio startup failed ({type(exc).__name__}). Check audio extra, models and devices.",
                file=sys.stderr,
            )
            return
        typed = None
        if args.voice_mode == "ptt" or (args.camera == "on" and sys.stdin.isatty()):

            def toggle():
                nonlocal typed
                line = sys.stdin.readline()
                if args.camera == "on" and line.strip() == "/camera-off":
                    asyncio.create_task(runtime.disable_camera())
                    return
                if not line:
                    loop.remove_reader(sys.stdin)
                    mic.pressed = False
                    return
                if args.voice_mode != "ptt":
                    if line.strip() and runtime.riddles:
                        if typed and not typed.done():
                            print("Дождитесь ответа зеркала.", file=sys.stderr)
                        else:
                            typed = asyncio.create_task(
                                _typed_voice_turn(runtime, line.strip())
                            )
                    return
                mic.pressed = not mic.pressed
                print("Listening" if mic.pressed else "Released", file=sys.stderr)

            loop = asyncio.get_running_loop()
            loop.add_reader(sys.stdin, toggle)
            devices.callback(loop.remove_reader, sys.stdin)
            if args.voice_mode == "ptt":
                print("Press Return to start speaking and again to release.", file=sys.stderr)
        print(f"Voice active ({language}, {args.voice_mode}) · Ctrl-C to exit", file=sys.stderr)
        async with VoiceSession(
            runtime,
            recognizer,
            tts,
            sink,
            vad=vad,
            echo=echo,
            mode=args.voice_mode,
            endpoint_ms=args.endpoint_ms,
            onset_ms=args.onset_ms,
            notify=lambda message: print(message, file=sys.stderr),
        ) as voice:
            try:
                await voice.listen(mic)
            finally:
                if typed:
                    typed.cancel()
                    await asyncio.gather(typed, return_exceptions=True)
                print(json.dumps(asdict(voice.health)), file=sys.stderr)
                if args.timings:
                    print(json.dumps(asdict(runtime.timings)), file=sys.stderr)


async def _display(runtime: Runtime, event: Event, audience: Audience, name: str):
    task = asyncio.create_task(runtime.handle(event, audience=audience))
    return await _drain_until(runtime, task, name)


async def _drain_until(runtime, task, name):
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


async def _camera_line(interactive):
    if not interactive:
        return (await asyncio.to_thread(input)).strip()
    print("> ", end="", flush=True)
    ready = asyncio.Event()
    loop = asyncio.get_running_loop()
    loop.add_reader(sys.stdin, ready.set)
    try:
        await ready.wait()
        return input().strip()
    finally:
        loop.remove_reader(sys.stdin)


async def _terminal(
    runtime: Runtime, audience: Audience, name: str, args: argparse.Namespace
) -> None:
    interactive = sys.stdin.isatty()
    if interactive:
        print(f"{name} ({args.profile}) · /quit to exit")
    while True:
        try:
            if args.camera == "on" or runtime.output.presentation:
                line = await _drain_until(
                    runtime, asyncio.create_task(_camera_line(interactive)), name
                )
                if line == "/camera-off":
                    await runtime.disable_camera()
                    continue
            else:
                line = input("> " if interactive else "").strip()
        except EOFError:
            return
        if line == "/quit":
            return
        if not line:
            continue
        if args.check_in:
            ids = vision_cli.IdentityStore(runtime.memory)
            token = ids.enrollment_token(args.session, args.player)
            if not token or token != args.check_in_token:
                print("Check-in expired or withdrawn. Ending session.", file=sys.stderr)
                return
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
    run = commands.add_parser("run", help="start a text or voice session")
    run.add_argument("--character", type=Path, required=True)
    run.add_argument("--profile", choices=["mock", "local"], default="mock")
    run.add_argument("--model", default="default_model")
    run.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    run.add_argument("--thinking", action="store_true")
    run.add_argument("--max-tokens", type=int, default=1024)
    run.add_argument("--prompt-bytes", type=int, default=8192)
    run.add_argument(
        "--present", choices=("head", "face", "terminal"), help="read-only public player screen"
    )
    run.add_argument(
        "--open-screen", action="store_true", help="open the public display in your browser"
    )
    run.add_argument(
        "--port", type=int, default=8047, help="loopback display port (0 for automatic)"
    )
    run.add_argument("--timings", action="store_true")
    run.add_argument("--input", choices=["text", "voice"], default="text")
    run.add_argument("--audio-models", type=Path, default=Path(".tools/voices"))
    run.add_argument(
        "--piper-voice", type=Path, help="trusted local vits-piper voice directory"
    )
    run.add_argument(
        "--language", choices=["ru", "en"], help="voice language (default from pack)"
    )
    run.add_argument("--speed", type=float, default=1.0)
    run.add_argument("--voice-mode", choices=["half", "duplex", "ptt"], default="half")
    run.add_argument("--endpoint-ms", type=int, default=440)
    run.add_argument("--onset-ms", type=int, default=100)
    run.add_argument("--echo-threshold", type=float, default=0.65)
    run.add_argument("--vad", type=int, choices=range(4), default=2)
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
    vision_cli.add_commands(commands, run)
    args = parser.parse_args()
    try:
        if args.command == "identity":
            asyncio.run(vision_cli.identity_command(args))
        elif args.command == "session":
            _session(args)
        elif args.command == "validate-character":
            print(f"Valid character: {load_character(args.character).id}")
        else:
            if args.command == "run" and args.faction and not args.player:
                parser.error("--faction requires --player")
            if args.command == "run":
                if args.objects and args.camera != "on":
                    parser.error("--objects requires --camera on")
                matching = args.recognize_arrivals or args.introductions
                if args.consented_session_faces and (
                    matching or args.camera != "on" or args.db
                ):
                    parser.error(
                        "--consented-session-faces requires --camera on without saved identity or dialogue"
                    )
                if matching and (args.camera != "on" or not args.db):
                    parser.error("automatic recognition requires --camera on and --db")
                if args.introductions and args.input == "voice" and args.voice_mode != "ptt":
                    parser.error("introductions require --voice-mode ptt for a solo visitor")
                if args.introductions and not 1 <= args.introduction_minutes <= YEAR_MINUTES:
                    parser.error("choose 1–525600 minutes")
                if matching and not sys.stdin.isatty():
                    parser.error("automatic matching requires interactive confirmation")
                if args.open_screen and not args.present:
                    parser.error("--open-screen requires --present")
                if args.present and args.player:
                    parser.error("player displays are for public sessions only")
                if args.camera == "on" and args.player:
                    parser.error("camera mode cannot assert --player")
                if args.check_in and (args.input != "text" or not args.player or not args.db):
                    parser.error("--check-in requires verified text with --player and --db")
            asyncio.run(_run(load_character(args.character), args))
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        print(f"numen: {str(exc)!r}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130
    return 0
