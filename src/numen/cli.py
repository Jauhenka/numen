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
from .providers.llm import DeepSeekLLM, FakeLLM, LLMChunk, LocalLLM
from .replay import replay
from .runtime import Runtime


def _provider(character, args):
    profile = getattr(args, "profile", "mock")
    if profile == "mock":
        lines = (character.persona.opening, *character.mock_replies)
        return FakeLLM(*([LLMChunk(text=line)] for line in lines), capture=False)
    options = {
        "thinking": args.thinking,
        "max_tokens": args.max_tokens,
        "prompt_bytes": args.prompt_bytes,
    }
    if args.model:
        options["model"] = args.model
    if profile == "deepseek":
        if args.base_url:
            raise ValueError("--base-url is only available for local models")
        print(
            "Cloud inference · prompts and retrieved context go to DeepSeek.", file=sys.stderr
        )
        return DeepSeekLLM(**options)
    if args.base_url:
        options["base_url"] = args.base_url
    return LocalLLM(**options)


async def _run(character: CharacterDefinition, args: argparse.Namespace) -> int | None:
    provider = _provider(character, args)
    if args.command in ("eval", "benchmark"):
        from .lab import measure

        return await measure(character, provider, args)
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
    game = None
    if args.embeddings:
        from .semantic import SemanticSearch

        encoder = SemanticSearch(args.embeddings)
        if args.larpstack:
            from .larpstack import GameIndex, load_chunks

            game = GameIndex(load_chunks(*args.larpstack, character.id), encoder)
            ready = await game.prepare(
                character.id, audience if args.input == "text" else Audience()
            )
            print(f"LarpStack · {len(ready)} accessible chunks", file=sys.stderr)
    async with (
        Runtime.open(
            character,
            provider,
            session_id=args.session,
            db_path=args.db,
            game=game,
            rolling_summary=args.rolling_summary,
        ) as runtime,
        AsyncExitStack() as screens,
        vision_cli.camera_session(runtime, args),
    ):
        if args.embeddings and runtime.memory:
            runtime.memory.semantic = encoder
        if args.inspect is not None:
            try:
                from .server import inspect_runtime
            except ImportError:
                raise RuntimeError("install the presentation extra") from None
            url = await screens.enter_async_context(inspect_runtime(runtime, args.inspect))
            print(f"Private inspector · {url}", file=sys.stderr, flush=True)
            if args.open_inspector:
                import webbrowser

                await asyncio.to_thread(webbrowser.open_new_tab, url)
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


def _synthesizer(character: CharacterDefinition, args: argparse.Namespace):
    from .providers.audio import Piper, SileroAidar

    if args.piper_voice:
        return Piper(args.piper_voice, args.speed)
    if character.language == "ru" and character.presentation.voice_id == "mirror_deep":
        try:
            tts = SileroAidar(args.audio_models / "v5_6_ru.pt")
        except (OSError, ImportError, ValueError, RuntimeError) as exc:
            print(
                f"Айдар недоступен ({type(exc).__name__}). Использую Piper Dmitri.",
                file=sys.stderr,
            )
        else:
            print("Голос зеркала · Айдар (Silero v5.6)", file=sys.stderr)
            return tts

    name = (
        "en_US-ljspeech-medium"
        if character.language == "en"
        else {"beacon_07": "ru_RU-denis-medium"}.get(
            character.presentation.voice_id, "ru_RU-dmitri-medium"
        )
    )
    return Piper(args.audio_models / ("vits-piper-" + name), args.speed)


async def _speaker(devices: AsyncExitStack, character: CharacterDefinition, rate: int, echo):
    from .providers.audio import Speaker

    if (
        sys.platform == "darwin"
        and character.language == "ru"
        and character.presentation.voice_id == "mirror_deep"
    ):
        from .providers.mac_audio import MacSpeaker

        try:
            return await devices.enter_async_context(MacSpeaker(rate, reference=echo))
        except (ImportError, OSError, RuntimeError) as exc:
            print(
                f"Вывод через AVAudioEngine недоступен ({type(exc).__name__}). "
                "Использую PortAudio.",
                file=sys.stderr,
            )
    return await devices.enter_async_context(Speaker(rate, reference=echo))


async def _voice(runtime: Runtime, character: CharacterDefinition, args: argparse.Namespace):
    from .providers.audio import Microphone, ReferenceEcho, WebRTCVAD, Whisper
    from .voice import VoiceSession

    language = character.language
    async with AsyncExitStack() as devices:
        try:
            if args.voice_mode == "ptt" and not sys.stdin.isatty():
                raise OSError("push-to-talk requires a terminal")
            recognizer = Whisper(args.audio_models / "sherpa-onnx-whisper-tiny", language)
            tts = await asyncio.to_thread(_synthesizer, character, args)
            vad = WebRTCVAD(args.vad)
            echo = ReferenceEcho(args.echo_threshold) if args.voice_mode == "duplex" else None
            sink = await _speaker(devices, character, tts.sample_rate, echo)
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
            if (
                args.camera == "on"
                or runtime.output.presentation
                or getattr(args, "inspect", None) is not None
            ):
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
    draft = commands.add_parser("larpstack-plan", help="print a closed game access template")
    draft.add_argument("game", type=Path)
    draft.add_argument("--character", type=Path, required=True)
    run.add_argument("--larpstack", nargs=2, type=Path, metavar=("GAME", "ACCESS"))
    bench = commands.add_parser("benchmark", help="measure synthetic dialogue latency")
    evaluate = commands.add_parser("eval", help="score synthetic character and privacy cases")
    for sub in (run, bench, evaluate):
        sub.add_argument("--profile", choices=["mock", "local", "deepseek"], default="mock")
        sub.add_argument("--model")
        sub.add_argument("--base-url")
        sub.add_argument("--thinking", action="store_true")
        sub.add_argument("--max-tokens", type=int, default=1024)
        sub.add_argument("--prompt-bytes", type=int, default=8192)
    for sub in (run, evaluate):
        sub.add_argument("--embeddings", help="loopback E5 embeddings base URL")
    for sub in (bench, evaluate):
        sub.add_argument("--runs", type=int, default=1)
        sub.add_argument("--output", type=Path)
    bench.add_argument(
        "--audio-models", type=Path, help="benchmark Whisper and Piper with synthetic speech"
    )
    bench.add_argument("--warmup", type=int, default=0)
    bench.add_argument("--character", type=Path)
    run.add_argument(
        "--open-inspector", action="store_true", help="open private dashboard in browser"
    )
    run.add_argument(
        "--inspect", type=int, metavar="PORT", help="private dashboard (0 for automatic)"
    )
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
    run.add_argument("--speed", type=float, default=1.0, help="Piper speech speed (0.5–2)")
    run.add_argument("--voice-mode", choices=["half", "duplex", "ptt"], default="half")
    run.add_argument("--endpoint-ms", type=int, default=440)
    run.add_argument("--onset-ms", type=int, default=100)
    run.add_argument("--echo-threshold", type=float, default=0.65)
    run.add_argument("--vad", type=int, choices=range(4), default=2)
    run.add_argument("--db", type=Path, help="enable local durable storage")
    run.add_argument("--session", default="local")
    run.add_argument(
        "--rolling-summary",
        action="store_true",
        help="summarize older private text turns using the selected model",
    )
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
        if args.command == "larpstack-plan":
            from .larpstack import plan

            print(plan(args.game, load_character(args.character).id).model_dump_json(indent=2))
        elif args.command == "identity":
            asyncio.run(vision_cli.identity_command(args))
        elif args.command == "session":
            _session(args)
        elif args.command == "validate-character":
            print(f"Valid character: {load_character(args.character).id}")
        else:
            if args.command == "run" and args.faction and not args.player:
                parser.error("--faction requires --player")
            if args.command == "run":
                if args.rolling_summary and (
                    not args.player or args.input != "text" or args.profile == "mock"
                ):
                    parser.error(
                        "--rolling-summary requires --player, text input and a local or deepseek profile"
                    )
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
                if args.open_inspector and args.inspect is None:
                    args.inspect = 0
                if args.open_screen and not args.present:
                    parser.error("--open-screen requires --present")
                if args.present and args.player:
                    parser.error("player displays are for public sessions only")
                if args.camera == "on" and args.player:
                    parser.error("camera mode cannot assert --player")
                if args.check_in and (args.input != "text" or not args.player or not args.db):
                    parser.error("--check-in requires verified text with --player and --db")
                if args.larpstack and not args.embeddings:
                    parser.error("--larpstack requires --embeddings")
                if args.embeddings and not (args.db or args.larpstack):
                    parser.error("--embeddings requires --db or --larpstack")
            if args.command == "eval" or (args.command == "benchmark" and not args.character):
                from .lab import fixture

                character = fixture()
            else:
                character = load_character(args.character)
            return asyncio.run(_run(character, args)) or 0
    except (OSError, ValueError, sqlite3.Error, RuntimeError) as exc:
        print(f"numen: {str(exc)!r}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print()
        return 130
    return 0
