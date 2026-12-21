# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import errno
import logging
import platform
import socket
import sys
from contextlib import ExitStack
from pathlib import Path

from starlette.types import ASGIApp, Receive, Scope, Send

from . import glimmer
from .catalog import DFLASH_DRAFTS, is_model
from .config import Settings
from .glimmer import server_options as server_options
from .glimmer import supports_images as supports_images
from .resources import OPENVINO_MODEL, native_dir, served_model_suffix

MINIMUM_MACOS = (26, 2)


def check_platform() -> None:
    # Wheel tags cannot express macOS minor versions after macOS 11.
    if platform.system() == "Darwin":
        version = platform.mac_ver()[0]
        if tuple(map(int, version.split(".")[:2])) < MINIMUM_MACOS:
            minimum = ".".join(map(str, MINIMUM_MACOS))
            raise ValueError(f"Serving requires macOS {minimum} or newer; found {version}.")


def bind_server(host: str, port: int, *, fixed_port: bool = False) -> socket.socket:
    """Reserve a listening socket before starting the model or client."""
    try:
        return socket.create_server((host, port), family=socket.AF_INET6 if ":" in host else socket.AF_INET)
    except OSError as error:
        if error.errno != errno.EADDRINUSE:
            raise
        hint = "Stop the service using this port and try again."
        if not fixed_port:
            alternate = port + 1 if port < 65535 else 8000
            hint += f" Or choose another port with --port {alternate}."
        raise ValueError(f"Address already in use: {host}:{port}. {hint}") from None


class QueuedRequests:
    """Queue agent foreground and auxiliary requests across all their workers."""

    def __init__(self, app: ASGIApp, concurrency: int):
        self.app = app
        self.slots = asyncio.Semaphore(concurrency)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/v1/chat/completions"
        ):
            await self.app(scope, receive, send)
            return

        # Keep the slot through the response body and upstream worker cleanup.
        async with self.slots:
            await self.app(scope, receive, send)


class WorkerStartup:
    """Report a worker that stops while the server starts in one line, without the server's traceback."""

    STARTUP_FAILED = "Application startup failed. Exiting."

    def __init__(self, app: ASGIApp, worker_error: type[Exception]):
        self.app = app
        self.worker_error = worker_error
        self.error: Exception | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return

        async def report(message):
            error = sys.exc_info()[1]
            if message["type"] == "lifespan.startup.failed" and isinstance(error, self.worker_error):
                # The worker has already printed why it stopped.
                self.error = error
                message = {**message, "message": ""}
            await send(message)

        await self.app(scope, receive, report)

    def filter(self, record: logging.LogRecord) -> bool:
        return self.error is None or record.getMessage() != self.STARTUP_FAILED


def resolve_model(path: Path) -> Path:
    path = path.expanduser()
    if path.is_dir():
        models = sorted(
            file
            for file in path.iterdir()
            if file.is_file() and is_model(file.name)
        )
        if not models:
            if (path / OPENVINO_MODEL).is_file():
                return path / OPENVINO_MODEL
            raise ValueError(f"No .pte or .ptn file found directly in {path}.")
        # A folder holding one export per build gives each build its own format.
        served = [file for file in models if file.suffix == served_model_suffix()]
        if len(models) > 1 and len(served) == 1:
            return served[0]
        if len(models) > 1:
            raise ValueError(
                f"Multiple models in {path}. Pass the explicit file with --model:\n"
                + "\n".join(f"  {file}" for file in models)
            )
        return models[0]
    if path.name in DFLASH_DRAFTS:
        raise ValueError(f"{path} is a DFlash draft. Pass the model next to it with --model.")
    if not path.is_file() or not (is_model(path.name) or path.name == OPENVINO_MODEL):
        raise ValueError(
            f"Expected an existing .pte or .ptn file or export directory: {path}.\n"
            "Run muse-inference pull --list to choose a model to download, "
            "or use --model /path/to/model.pte for a local file."
        )
    return path


def serve(
    model: Path,
    settings: Settings,
    listener: socket.socket | None = None,
    *,
    api_dialect: str = "openai",
    evict_idle_sessions: bool = False,
    queue_requests: bool = False,
) -> None:
    check_platform()
    if model.name != OPENVINO_MODEL and glimmer.installed_backend() == "openvino":
        from .download import missing_model_hint

        raise ValueError(missing_model_hint())
    with ExitStack() as stack:
        listeners = [listener] if listener is not None else []
        if listener is None:
            addresses = socket.getaddrinfo(
                settings.host or None, settings.port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE,
            )
            # Match asyncio's hostname resolution, including both localhost loopbacks.
            for family, _, _, _, address in dict.fromkeys(addresses):
                host, _ = socket.getnameinfo(address, socket.NI_NUMERICHOST | socket.NI_NUMERICSERV)
                try:
                    listeners.append(stack.enter_context(bind_server(host, settings.port)))
                except OSError as error:
                    if error.errno not in {errno.EAFNOSUPPORT, errno.EPROTONOSUPPORT}:
                        raise
            if not listeners:
                raise OSError(f"No supported listening addresses for {settings.host!r}")
        if model.name != OPENVINO_MODEL and not (native_dir() / settings.worker).is_file():
            raise ValueError("Native runtime missing. Reinstall muse-inference.")
        import uvicorn

        from ._vendor.llm_server.hud.metrics import Metrics
        from ._vendor.llm_server.worker_client import WorkerError
        from .timings import RequestMetrics, TimingHeaders

        app = glimmer.build_app(model, settings, api_dialect=api_dialect, evict_idle_sessions=evict_idle_sessions)
        hud = app.state.telemetry
        app.state.telemetry = RequestMetrics(hud if hud is not None else Metrics(), hud is not None)
        app.add_middleware(TimingHeaders)
        if queue_requests:
            app = QueuedRequests(app, settings.concurrency)

        startup = WorkerStartup(app, WorkerError)
        config = uvicorn.Config(startup, host=settings.host, port=settings.port, log_level="info")
        server_log = logging.getLogger("uvicorn.error")
        server_log.addFilter(startup)
        server = uvicorn.Server(config)
        try:
            server.run(sockets=listeners)
        except SystemExit:
            if startup.error is None:
                raise
            raise ValueError(str(startup.error)) from None
        finally:
            server_log.removeFilter(startup)
        # Some uvicorn releases return from run() after a failed startup instead of exiting.
        if startup.error is not None:
            raise ValueError(str(startup.error))
        if not server.started:
            raise SystemExit(3)
