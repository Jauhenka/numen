"""Loopback-only, read-only player display. The terminal remains the operator."""

import asyncio
import secrets
import socket
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from .presentation import Hello, Presentation

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
FILES = {name: WEB / name for name in ("index.html", "style.css", "player.js", "stage.js")}
FILES["oracle.glb"] = ROOT / "characters/oracle/assets/oracle.glb"


def _local_app(port):
    app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
    host = f"127.0.0.1:{port}"

    @app.middleware("http")
    async def local(request: Request, call_next):
        if request.headers.get("host") != host:
            return Response(status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            f"connect-src 'self' ws://{host}; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
        )
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    return app


def inspector_app(runtime, port, token):
    app = _local_app(port)
    assets = Path(__file__).with_name("inspector")

    @app.get("/")
    async def index():
        return FileResponse(assets / "index.html")

    @app.get("/dashboard.js")
    async def script():
        return FileResponse(assets / "dashboard.js")

    @app.get("/dashboard.css")
    async def style():
        return FileResponse(assets / "dashboard.css")

    @app.get("/snapshot")
    async def snapshot(request: Request):
        if not secrets.compare_digest(
            request.headers.get("authorization", "").encode(), ("Bearer " + token).encode()
        ):
            return Response(status_code=403)
        return runtime.inspector.snapshot(runtime)

    return app


def build_app(view: Presentation, port: int, mode: str, avatar="oracle"):
    app = _local_app(port)
    host = f"127.0.0.1:{port}"

    @app.get("/")
    async def index():
        return Response(
            FILES["index.html"]
            .read_text()
            .replace("__MODE__", mode)
            .replace("__AVATAR__", avatar),
            media_type="text/html",
        )

    @app.get("/{name}")
    async def resource(name: str):
        file = FILES.get(name)
        if (
            not file
            or file.is_symlink()
            or not file.is_file()
            or not file.resolve().is_relative_to(ROOT)
        ):
            return Response(status_code=404)
        return FileResponse(file)

    @app.websocket("/events")
    async def events(ws: WebSocket):
        if ws.headers.get("host") != host or ws.headers.get("origin") != f"http://{host}":
            await ws.close(code=1008)
            return
        await ws.accept()
        try:
            hello = Hello.model_validate_json(await asyncio.wait_for(ws.receive_text(), 3))
            if not secrets.compare_digest(hello.token, view.token):
                raise ValueError("invalid hello")
        except (ValueError, TypeError, KeyError, TimeoutError, WebSocketDisconnect):
            await ws.close(code=1008)
            return

        async def send():
            async with view.subscribe() as frames:
                while True:
                    frame = await frames.get()
                    await asyncio.wait_for(ws.send_text(frame.model_dump_json()), 2)

        sender = asyncio.create_task(send())
        receiver = asyncio.create_task(ws.receive())
        try:
            await asyncio.wait((sender, receiver), return_when=asyncio.FIRST_COMPLETED)
            if receiver.done() and receiver.result()["type"] != "websocket.disconnect":
                await ws.close(code=1008)
            elif sender.done():
                await ws.close(code=1011)
        finally:
            for task in (sender, receiver):
                task.cancel()
            await asyncio.gather(sender, receiver, return_exceptions=True)

    return app


class _Server(uvicorn.Server):
    # The enclosing CLI owns SIGINT and shutdown.
    def capture_signals(self):
        return nullcontext()


@asynccontextmanager
async def serve(runtime, mode, port):
    view = Presentation(runtime)
    try:
        async with _listen(
            port, view.token, lambda p: build_app(view, p, mode, runtime.avatar)
        ) as url:
            yield url
    finally:
        runtime.output.presentation = None


@asynccontextmanager
async def inspect_runtime(runtime, port):
    token = secrets.token_urlsafe(32)
    async with _listen(port, token, lambda p: inspector_app(runtime, p, token)) as url:
        yield url


@asynccontextmanager
async def _listen(port, token, factory):
    if not 0 <= port <= 65535:
        raise ValueError("invalid presentation port")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
        port = sock.getsockname()[1]
        server = _Server(
            uvicorn.Config(
                factory(port),
                access_log=False,
                log_level="error",
                lifespan="off",
                ws_max_size=1024,
                ws_max_queue=2,
                timeout_graceful_shutdown=2,
                proxy_headers=False,
            )
        )
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("screen startup failed")
                await asyncio.sleep(0.01)
            yield f"http://127.0.0.1:{port}/#{token}"
        finally:
            server.should_exit = True
            await task
