"""Local, organizer-operated camera controls and one-person check-in."""

import asyncio
import os
import signal
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from pydantic import TypeAdapter

from .cast import YEAR_MINUTES, duration
from .identity import (
    ArrivalMatcher,
    ArrivalName,
    ConsentRecord,
    IdentityStore,
    SessionFaces,
    check_in,
)
from .introductions import Introductions
from .memory import MemoryRepository, MemoryScope
from .providers.vision import Camera, Device


def add_commands(commands, run):
    run.add_argument(
        "--objects",
        action="store_true",
        help="track and react to configured objects on the camera feed",
    )
    run.add_argument(
        "--camera", choices=("off", "on"), default="off", help="anonymous gaze by default"
    )
    run.add_argument(
        "--check-in",
        action="store_true",
        help="also require a consented solo match before verified text",
    )
    run.add_argument(
        "--recognize-arrivals",
        action="store_true",
        help="match consenting solo arrivals in a controlled game area",
    )
    run.add_argument(
        "--consented-session-faces",
        action="store_true",
        help="confirm all guests consent to in-memory solo face matching and public riddle greetings until camera off",
    )
    run.add_argument(
        "--introductions",
        action="store_true",
        help="ask for public names and remember consenting solo visitors in this game",
    )
    run.add_argument(
        "--introduction-minutes",
        type=int,
        default=YEAR_MINUTES,
        help="fixed lifetime from introduction, 1–525600 minutes",
    )
    run.add_argument("--vision-models", type=Path, default=Path(".tools/vision"))
    identity = commands.add_parser("identity", help="attended local face check-in")
    operations = identity.add_subparsers(dest="operation", required=True)
    for operation in ("enroll", "check", "revoke", "end", "prepare"):
        parser = operations.add_parser(operation)
        parser.add_argument("--db", type=Path, required=True)
        parser.add_argument("--session", required=True)
        if operation not in ("end", "prepare"):
            parser.add_argument("--player", required=True)
        if operation in ("enroll", "check", "prepare"):
            parser.add_argument("--vision-models", type=Path, default=Path(".tools/vision"))
        if operation == "enroll":
            parser.add_argument(
                "--arrival-name",
                help="opt into automatic matching and public greetings using this game name",
            )
            parser.add_argument("--minutes", type=int, default=YEAR_MINUTES)


async def identity_command(args):
    operation = "check" if args.command == "run" else args.operation
    interactive = operation in ("enroll", "check")
    if interactive and not sys.stdin.isatty():
        raise ValueError("face check-in requires interactive consent")
    if operation not in ("enroll", "prepare") and not args.db.is_file():
        raise ValueError("session database does not exist")
    MemoryScope(
        session_id=args.session, character_id="check", subject_id=getattr(args, "player", None)
    )
    with MemoryRepository(args.db) as repo:
        ids = IdentityStore(repo)
        if operation == "prepare":
            from .cast_editor import prepare

            prepare(ids, args.session, args.vision_models)
            return
        if operation == "end":
            ids.end_session(args.session)
            print("Game face enrollment ended.", file=sys.stderr)
            return
        if operation == "revoke":
            ids.revoke(args.session, args.player)
            print("Revoked and deleted subject data.", file=sys.stderr)
            return
        enroll = operation == "enroll"
        if enroll and not 1 <= args.minutes <= YEAR_MINUTES:
            raise ValueError("choose 1–525600 minutes")
        name = getattr(args, "arrival_name", None)
        if name is not None:
            try:
                TypeAdapter(ArrivalName).validate_python(name)
            except ValueError:
                raise ValueError(
                    "choose a game name of 1–32 letters with at most one hyphen"
                ) from None
        token = ids.enrollment_token(args.session, args.player)
        if not enroll and not token:
            raise ValueError("no active enrollment")
        print(
            f"Game {args.session} · player {args.player} · camera OFF. Only proceed alone in a controlled area.",
            file=sys.stderr,
        )
        if name:
            print(
                "Also allow automatic matching during play in this controlled area. "
                f"The character may say and display your public game name «{name}» to others. "
                "Matching can be wrong. Decline to keep playing anonymously.",
                file=sys.stderr,
            )
        if enroll:
            print(
                f"Store three face templates locally for comparisons with consenting players in this game. "
                f"Permission ends at game end or after {duration(args.minutes)}, whichever comes first. "
                "The organizer can revoke and erase your templates and tagged memories.",
                file=sys.stderr,
            )
        else:
            print(
                "Compare your face locally with this game's active enrollments. No new templates saved.",
                file=sys.stderr,
            )
        print(
            "No images saved. Manual play is available. Ctrl-C stops capture.", file=sys.stderr
        )
        version = repo.privacy_version(args.session)
        try:
            answer = input("Type I CONSENT to proceed > ")
        except EOFError:
            answer = ""
        if (
            answer != "I CONSENT"
            or version != repo.privacy_version(args.session)
            or token != ids.enrollment_token(args.session, args.player)
        ):
            raise ValueError("declined, camera off")
        now = repo.clock()
        grant = (
            ConsentRecord(
                session_id=args.session,
                player_id=args.player,
                granted=True,
                arrival_name=name,
                granted_at=now,
                expires_at=now + timedelta(minutes=args.minutes),
            )
            if enroll
            else None
        )
        print(
            "Camera ON · solo enrollment" if enroll else "Camera ON · solo recognition",
            file=sys.stderr,
        )
        try:
            result = await check_in(
                ids,
                args.session,
                args.player,
                Device(args.vision_models).samples,
                confirmed=True,
                enrollment=grant,
            )
        except (ValueError, OSError, TimeoutError):
            raise ValueError("check-in failed, use manual identification") from None
        finally:
            print("Camera off requested.", file=sys.stderr)
        if not enroll and (
            result.player_id != args.player
            or token != ids.enrollment_token(args.session, args.player)
        ):
            raise ValueError("unknown or ambiguous, use manual identification")
        print(
            "Enrolled." if enroll else "Match confirmed. Verify the speaker independently.",
            file=sys.stderr,
        )
        return token


@asynccontextmanager
async def camera_session(runtime, args):
    if args.camera == "off":
        yield
        return
    if not (args.vision_models / "face_detection_yunet_2023mar.onnx").is_file():
        print(
            "Camera unavailable · missing detector. Continuing without vision.", file=sys.stderr
        )
        yield
        return
    arrivals = None
    introductions = getattr(args, "introductions", False)
    if getattr(args, "consented_session_faces", False):
        if not runtime.riddles:
            raise ValueError("session faces require a public riddle pack")
        if (args.vision_models / "face_recognition_sface_2021dec.onnx").is_file():
            arrivals = SessionFaces(
                args.session,
                confirmed=True,
                notify=lambda message: print(message, file=sys.stderr),
            )
        else:
            print("Нет модели SFace. Продолжаю без узнавания лиц.", file=sys.stderr)
    elif args.recognize_arrivals or introductions:
        if not sys.stdin.isatty() or runtime.memory is None:
            raise ValueError("arrival matching requires interactive consent and local storage")
        if introductions:
            print(
                f"One visitor at a time. Before entry, explain local face comparison and the anonymous alternative. "
                f"Giving a game name saves a face template and public dialogue for {duration(args.introduction_minutes)} "
                "or until game end. Conversations can be recalled aloud. Only this visitor may type or use push-to-talk.",
                file=sys.stderr,
            )
        print(
            "Automatic face matching and public greetings. Keep the area closed to bystanders. "
            "Confirm everyone who can enter has opted in. Use /camera-off if that changes.",
            file=sys.stderr,
        )
        try:
            confirmed = input("Type ALL OPTED IN to enable recognition > ") == "ALL OPTED IN"
        except EOFError:
            confirmed = False
        if not confirmed:
            raise ValueError("declined, camera off")
        store = IdentityStore(runtime.memory)

        def notify(message):
            print(message, file=sys.stderr)

        if introductions:
            arrivals = Introductions(
                store,
                args.session,
                confirmed=True,
                notify=notify,
                minutes=args.introduction_minutes,
            )
        else:
            arrivals = ArrivalMatcher(store, args.session, confirmed=True, notify=notify)
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    detector = None
    if getattr(args, "objects", False) and runtime.objects.rules:
        from .providers.objects import NanoDet

        try:
            detector = NanoDet(args.vision_models)
            print("Local object tracking ON.", file=sys.stderr)
        except Exception:  # noqa: BLE001 - optional native backend
            print("Object detector unavailable. Continuing with faces.", file=sys.stderr)
    provider = Camera(
        runtime.scope.session_id,
        runtime.scope.character_id,
        Device(
            args.vision_models, detector=detector, on_objects=runtime.observe_objects
        ).frames(arrivals=arrivals),
    )
    print(
        "Camera ON · recognition ON for opted-in arrivals · /camera-off to stop"
        if arrivals
        else "Camera ON · anonymous tracking · recognition OFF · /camera-off to stop",
        file=sys.stderr,
    )

    async def watch():
        await runtime.watch_camera(provider, arrivals=arrivals)
        if runtime.camera_status == "failed":
            print("Camera unavailable · continuing without vision.", file=sys.stderr)
        else:
            print("Camera off.", file=sys.stderr)

    watcher = asyncio.create_task(watch())
    timer = asyncio.create_task(runtime.run_timer(stop))
    if hasattr(signal, "SIGUSR1"):
        loop.add_signal_handler(
            signal.SIGUSR1, lambda: asyncio.create_task(runtime.disable_camera())
        )
        print(f"Stop camera with kill -USR1 {os.getpid()}", file=sys.stderr)
    try:
        await asyncio.sleep(0)
        yield
    finally:
        if hasattr(signal, "SIGUSR1"):
            loop.remove_signal_handler(signal.SIGUSR1)
        stop.set()
        timer.cancel()
        await asyncio.gather(timer, return_exceptions=True)
        await runtime.disable_camera()
        await watcher
