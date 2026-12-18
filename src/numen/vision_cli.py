"""Local, organizer-operated camera controls and one-person check-in."""

import asyncio
import os
import signal
import sys
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path

from .identity import ConsentRecord, IdentityStore, check_in
from .memory import MemoryRepository, MemoryScope
from .providers.vision import Camera, Device


def add_commands(commands, run):
    run.add_argument(
        "--camera", choices=("off", "on"), default="off", help="anonymous gaze only"
    )
    run.add_argument(
        "--check-in",
        action="store_true",
        help="also require a consented solo match before verified text",
    )
    run.add_argument("--vision-models", type=Path, default=Path(".tools/vision"))
    identity = commands.add_parser("identity", help="attended local face check-in")
    operations = identity.add_subparsers(dest="operation", required=True)
    for operation in ("enroll", "check", "revoke", "end"):
        parser = operations.add_parser(operation)
        parser.add_argument("--db", type=Path, required=True)
        parser.add_argument("--session", required=True)
        if operation != "end":
            parser.add_argument("--player", required=True)
        if operation in ("enroll", "check"):
            parser.add_argument("--vision-models", type=Path, default=Path(".tools/vision"))
        if operation == "enroll":
            parser.add_argument("--minutes", type=int, default=120)


async def identity_command(args):
    operation = "check" if args.command == "run" else args.operation
    interactive = operation in ("enroll", "check")
    if interactive and not sys.stdin.isatty():
        raise ValueError("face check-in requires interactive consent")
    if operation != "enroll" and not args.db.is_file():
        raise ValueError("session database does not exist")
    MemoryScope(
        session_id=args.session, character_id="check", subject_id=getattr(args, "player", None)
    )
    with MemoryRepository(args.db) as repo:
        ids = IdentityStore(repo)
        if operation == "end":
            ids.end_session(args.session)
            print("Game face enrollment ended.", file=sys.stderr)
            return
        if operation == "revoke":
            ids.revoke(args.session, args.player)
            print("Revoked and deleted subject data.", file=sys.stderr)
            return
        enroll = operation == "enroll"
        if enroll and not 1 <= args.minutes <= 1440:
            raise ValueError("choose 1–1440 minutes")
        token = ids.enrollment_token(args.session, args.player)
        if not enroll and not token:
            raise ValueError("no active enrollment")
        print(
            f"Game {args.session} · player {args.player} · camera OFF. Only proceed alone in a controlled area.",
            file=sys.stderr,
        )
        if enroll:
            print(
                f"Store three face templates locally for comparisons with consenting players in this game. "
                f"Permission ends at game end or after {args.minutes} minutes, whichever comes first. "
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
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    provider = Camera(
        runtime.scope.session_id,
        runtime.scope.character_id,
        Device(args.vision_models).frames(),
    )
    print(
        "Camera ON · anonymous tracking · recognition OFF · /camera-off to stop",
        file=sys.stderr,
    )

    async def watch():
        await runtime.watch_camera(provider)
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
