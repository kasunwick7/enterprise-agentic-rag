"""Run LLM-written Python safely (the ``python_analysis`` tool).

Code an LLM wrote is untrusted input. Here, it could have been steered by a prompt injection
hidden in a document or a tool result. Three layers, so no single mistake is enough:

1. **Static checks** (``check_code``) before anything runs. Only allow-listed imports. No
   ``open``/``eval``/``exec``/``__import__``/``getattr``, and no attribute or name starting
   with ``_``, which closes the ``().__class__.__mro__...`` route out of a restricted scope.
2. **Restricted runtime** inside the sandbox (``infra/sandbox/runner.py``): minimal builtins,
   and an import hook that refuses anything outside the allow-list.
3. **Isolation**. ``DockerSandbox``: a fresh container per run. No network, read-only
   filesystem with a small ``/tmp``, memory/CPU/process caps, every Linux capability
   dropped, ``no-new-privileges``, and an unprivileged user. The container is killed at the
   timeout. ``ServiceSandbox``: the same limits on one long-running container, reached over a
   Unix socket, with a fresh process and user per run (``infra/sandbox/server.py``). It is for
   an API that is itself a container and must not be given the Docker socket (ADR 014).

Layers 1 and 2 are bypassable in theory (Python was never designed to be sandboxed in
process); layer 3 is the real boundary. ``LocalSandbox`` has only layers 1 and 2, so it is
for development without Docker and is refused in production (config validator).

The code gets the turn's earlier tool results as ``data`` (a dict keyed by result id, e.g.
``data["T1"]``), so the LLM analyses the real numbers instead of retyping them.
"""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx

from bank_assistant.config import SandboxSettings
from bank_assistant.errors import (
    SandboxUnavailableError,
    ToolError,
    ToolInputError,
    ToolTimeoutError,
)
from bank_assistant.logging_setup import get_logger
from bank_assistant.resilience.guard import Dependency, Resilience

log = get_logger(__name__)

ALLOWED_MODULES = frozenset(
    {
        "math",
        "statistics",
        "json",
        "datetime",
        "collections",
        "itertools",
        "functools",
        "re",
        "decimal",
        "fractions",
        "pandas",
        "numpy",
    }
)
FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "__import__",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "breakpoint",
        "help",
        "exit",
        "quit",
        "memoryview",
        "type",
        "super",
        "object",
    }
)
MAX_CODE_CHARS = 8000
MAX_DATA_BYTES = 1_000_000
RUNNER = Path(__file__).resolve().parents[3] / "infra" / "sandbox" / "runner.py"


def check_code(code: str) -> None:
    """Raise ToolInputError if the code uses anything outside the allowed subset."""
    if len(code) > MAX_CODE_CHARS:
        raise ToolInputError(f"code is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ToolInputError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _check_module(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level or not node.module:
                raise ToolInputError("relative imports are not allowed")
            _check_module(node.module)
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("_")):
            raise ToolInputError(f"use of {node.id!r} is not allowed")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ToolInputError(f"access to attribute {node.attr!r} is not allowed")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await)):
            raise ToolInputError(f"{type(node).__name__} is not allowed")
        # File access through pandas/numpy (read_csv, to_csv, ..., np.load) is blocked by the
        # sandbox (read-only, no network); calling them by name is refused here as well.
        elif (
            isinstance(node, ast.Attribute)
            and node.attr.startswith(("read_", "to_", "load"))
            and node.attr not in _SAFE_CONVERSIONS
        ):
            raise ToolInputError(f"I/O method {node.attr!r} is not allowed")


_SAFE_CONVERSIONS = frozenset({"to_dict", "to_list", "to_string", "to_numpy", "to_markdown"})


def _check_module(name: str) -> None:
    if name.split(".")[0] not in ALLOWED_MODULES:
        allowed = ", ".join(sorted(ALLOWED_MODULES))
        raise ToolInputError(f"import of {name!r} is not allowed (allowed: {allowed})")


@dataclass(frozen=True)
class SandboxResult:
    ok: bool
    stdout: str
    error: str | None = None
    duration_ms: float = 0.0


class Sandbox(Protocol):
    async def run(self, code: str, data: dict[str, Any]) -> SandboxResult: ...


def _payload(code: str, data: dict[str, Any]) -> bytes:
    check_code(code)
    payload = json.dumps({"code": code, "data": data}, default=str).encode("utf-8")
    if len(payload) > MAX_DATA_BYTES:
        raise ToolInputError("the data passed to the analysis is too large")
    return payload


def _parse(raw: bytes, stderr: bytes, max_chars: int, duration_ms: float) -> SandboxResult:
    try:
        result = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        # No JSON: the process died (out of memory, killed). stderr explains; keep it short.
        reason = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
        return SandboxResult(False, "", f"the analysis process failed: {reason[0][:200]}")
    return _result(result, max_chars, duration_ms)


def _result(result: dict[str, Any], max_chars: int, duration_ms: float) -> SandboxResult:
    stdout = str(result.get("stdout", ""))
    if len(stdout) > max_chars:
        stdout = stdout[:max_chars] + "\n... (output truncated)"
    return SandboxResult(bool(result.get("ok")), stdout, result.get("error"), duration_ms)


async def _run_process(
    argv: list[str], payload: bytes, timeout_s: float, on_timeout: list[str] | None = None
) -> tuple[bytes, bytes, float]:
    """Run in a worker thread: asyncio subprocesses need the Proactor loop on Windows, and
    we run on the selector loop (aio.py)."""
    loop = asyncio.get_running_loop()
    started = loop.time()

    def blocking() -> subprocess.CompletedProcess[bytes]:
        try:
            return subprocess.run(  # noqa: S603 - argv is built here, never from input
                argv, input=payload, capture_output=True, timeout=timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            if on_timeout:
                subprocess.run(on_timeout, capture_output=True, check=False, timeout=15)  # noqa: S603
            raise

    try:
        done = await asyncio.to_thread(blocking)
    except subprocess.TimeoutExpired as exc:
        raise ToolTimeoutError(f"analysis exceeded {timeout_s:.0f} s") from exc
    return done.stdout, done.stderr, (loop.time() - started) * 1000


class DockerSandbox:
    def __init__(self, settings: SandboxSettings) -> None:
        self.settings = settings

    def argv(self, name: str) -> list[str]:
        s = self.settings
        return [
            s.docker_binary, "run", "--rm", "-i", "--name", name,
            "--network", "none",            # no network at all
            "--read-only",                  # nothing on disk can be changed ...
            "--tmpfs", "/tmp:rw,size=16m,noexec,nosuid",  # noqa: S108 - small scratch dir
            "--memory", s.memory, "--memory-swap", s.memory,
            "--cpus", str(s.cpus),
            "--pids-limit", "64",           # no fork bombs
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",        # nobody
            s.image,
        ]  # fmt: skip

    async def ping(self) -> None:
        """Health check: Docker answers and the sandbox image exists."""
        argv = [
            self.settings.docker_binary,
            "image",
            "inspect",
            "--format",
            "ok",
            self.settings.image,
        ]
        stdout, _, _ = await _run_process(argv, b"", 10)
        if b"ok" not in stdout:
            raise ToolInputError(f"sandbox image {self.settings.image} not found")

    async def run(self, code: str, data: dict[str, Any]) -> SandboxResult:
        payload = _payload(code, data)
        name = f"helix-sbx-{uuid.uuid4().hex[:12]}"
        kill = [self.settings.docker_binary, "kill", name]
        stdout, stderr, ms = await _run_process(
            self.argv(name), payload, self.settings.timeout_s, on_timeout=kill
        )
        result = _parse(stdout, stderr, self.settings.max_output_chars, ms)
        log.info("sandbox_run", mode="docker", ok=result.ok, duration_ms=round(ms))
        return result


class ServiceSandbox:
    """A running sandbox container, reached over a Unix socket it shares with the API."""

    def __init__(
        self, settings: SandboxSettings, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.settings = settings
        self._transport = transport  # tests; otherwise a new socket connection per call

    async def _send(self, method: str, path: str, timeout_s: float, **kw: Any) -> httpx.Response:
        transport = self._transport or httpx.AsyncHTTPTransport(uds=self.settings.socket_path)
        timeout = httpx.Timeout(timeout_s, connect=2.0)
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://sandbox", timeout=timeout
            ) as client:
                return await client.request(method, path, **kw)
        except httpx.HTTPError as exc:
            raise SandboxUnavailableError(f"sandbox service: {type(exc).__name__}") from exc

    async def ping(self) -> None:
        response = await self._send("GET", "/health", 2.0)
        if response.status_code != 200:
            raise SandboxUnavailableError(f"sandbox service: HTTP {response.status_code}")

    async def run(self, code: str, data: dict[str, Any]) -> SandboxResult:
        payload = json.loads(_payload(code, data))  # checked, and made JSON-safe
        payload["timeout_s"] = self.settings.timeout_s
        started = time.perf_counter()
        # The service enforces the limit; the extra seconds cover waiting for a free slot.
        response = await self._send("POST", "/run", self.settings.timeout_s + 12.0, json=payload)
        ms = (time.perf_counter() - started) * 1000
        if response.status_code == 504:
            raise ToolTimeoutError(f"analysis exceeded {self.settings.timeout_s:.0f} s")
        if response.status_code != 200:
            raise SandboxUnavailableError(f"sandbox service: HTTP {response.status_code}")
        result = _result(response.json(), self.settings.max_output_chars, ms)
        log.info("sandbox_run", mode="service", ok=result.ok, duration_ms=round(ms))
        return result


class LocalSandbox:
    """Development only: the same runner in a subprocess, without container isolation."""

    def __init__(self, settings: SandboxSettings) -> None:
        self.settings = settings

    async def run(self, code: str, data: dict[str, Any]) -> SandboxResult:
        payload = _payload(code, data)
        argv = [sys.executable, "-I", str(RUNNER)]
        stdout, stderr, ms = await _run_process(argv, payload, self.settings.timeout_s)
        result = _parse(stdout, stderr, self.settings.max_output_chars, ms)
        log.info("sandbox_run", mode="local", ok=result.ok, duration_ms=round(ms))
        return result


def build_sandbox(settings: SandboxSettings) -> Sandbox | None:
    if settings.mode == "docker":
        return DockerSandbox(settings)
    if settings.mode == "service":
        return ServiceSandbox(settings)
    if settings.mode == "local":
        log.warning("sandbox_local_mode", note="analysis code runs without isolation (dev only)")
        return LocalSandbox(settings)
    return None


class GuardedSandbox:
    """The sandbox behind a breaker, a hard timeout and fault injection (ADR 010).

    Code that fails (an exception, a disallowed import) is a working sandbox and is not
    counted; only the sandbox itself failing (Docker down, a hang) opens the breaker.
    """

    def __init__(self, inner: Sandbox, dep: Dependency) -> None:
        self.inner = inner
        self.dep = dep

    async def run(self, code: str, data: dict[str, Any]) -> SandboxResult:
        return await self.dep.call(lambda: self.inner.run(code, data))

    async def ping(self) -> None:
        ping = getattr(self.inner, "ping", None)
        if ping is not None:
            await ping()


def guard_sandbox(sandbox: Sandbox, resilience: Resilience, timeout_s: float) -> GuardedSandbox:
    # The container has its own limit; this outer bound also covers starting it.
    dep = resilience.dependency(
        "sandbox", ToolError, timeout_s=timeout_s + 15.0, label="Python sandbox"
    )
    return GuardedSandbox(sandbox, dep)
