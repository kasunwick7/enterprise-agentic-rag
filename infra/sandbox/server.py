"""The sandbox as a service: HTTP on a Unix socket, for the Compose stack (ADR 014).

The assistant must run untrusted code without holding the Docker socket, because whoever holds
that socket owns the host. So this container waits for code instead of being started per run:

* The container has **no network at all** (``network_mode: none``). The only way in or out is
  the socket file it shares with the API.
* Every run is a **fresh process under its own unprivileged user**. This server keeps just
  enough privilege to switch to that user and to kill it (SETUID, SETGID, KILL).
* The run's user can write nowhere: the filesystem is read-only and ``/dev/shm`` is absent.
  Memory, CPU time, processes and file size are capped, and everything the user still runs is
  killed when the run ends, so nothing survives into the next one.

    GET  /health  -> {"status": "ok"}
    POST /run     {"code": ..., "data": ..., "timeout_s": 20}
         200 the runner's JSON result (also when the code itself failed)
         413 too large, 503 every slot busy, 504 the run hit its time limit

Standard library only: less code inside the boundary.
"""

import contextlib
import json
import os
import queue
import socketserver
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

SOCKET = Path(os.environ.get("SANDBOX_SOCKET", "/run/sandbox/sandbox.sock"))
RUNNER = Path(__file__).with_name("runner.py")
RUN_UIDS = (20001, 20002)  # one per parallel run; no account, no files, no group
MAX_REQUEST_BYTES = 1_200_000
MAX_OUTPUT_BYTES = 1_000_000
MAX_TIMEOUT_S = 60.0
WAIT_FOR_SLOT_S = 10.0
MEMORY_BYTES = 1024 * 1024 * 1024  # address space; the container's own limit caps real memory

slots: "queue.Queue[int]" = queue.Queue()
for _uid in RUN_UIDS:
    slots.put(_uid)


def command(timeout_s: float) -> list[str]:
    return [
        "choom", "-n", "1000", "--",  # out of memory: the kernel kills the run, not the server
        "prlimit",
        f"--as={MEMORY_BYTES}",
        f"--cpu={int(timeout_s) + 1}",
        "--nproc=16",
        "--fsize=0",
        "--core=0",
        "--nofile=64",
        "--",
        sys.executable, "-I", str(RUNNER),
    ]  # fmt: skip


def _become(uid: int) -> dict:
    return {"user": uid, "group": uid, "extra_groups": [], "start_new_session": True}


def kill_all(uid: int) -> None:
    """Kill every process of the run's user, including ones that left its process group."""
    code = "import os, signal; os.kill(-1, signal.SIGKILL)"
    subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-I", "-S", "-c", code], check=False, stderr=subprocess.DEVNULL,
        timeout=10, **_become(uid),
    )  # fmt: skip


def run(payload: bytes, timeout_s: float, uid: int) -> tuple[int, dict]:
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "OPENBLAS_NUM_THREADS": "1"}
    process = subprocess.Popen(  # noqa: S603 - fixed argv; the untrusted code goes to stdin
        command(timeout_s), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, env=env, cwd="/", **_become(uid),
    )  # fmt: skip
    chunks: list[bytes] = []

    def feed() -> None:
        with contextlib.suppress(OSError):
            process.stdin.write(payload)
            process.stdin.close()

    def drain() -> None:
        # Bounded: code that escapes the runner cannot fill this server's memory.
        with contextlib.suppress(OSError, ValueError):
            chunks.append(process.stdout.read(MAX_OUTPUT_BYTES + 1))

    writer = threading.Thread(target=feed, daemon=True)
    reader = threading.Thread(target=drain, daemon=True)
    writer.start()
    reader.start()
    try:
        reader.join(timeout_s)
        if reader.is_alive():
            return 504, {"error": "time limit"}
        raw = chunks[0] if chunks else b""
        if len(raw) > MAX_OUTPUT_BYTES:
            return 200, {"ok": False, "stdout": "", "error": "the output is too large"}
        with contextlib.suppress(ValueError):
            result = json.loads(raw)
            if isinstance(result, dict):
                return 200, result
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(1)
        reason = f"the analysis process died (exit code {process.returncode}); out of memory?"
        return 200, {"ok": False, "stdout": "", "error": reason}
    finally:
        try:
            kill_all(uid)
            process.wait(10)
        except Exception:
            # Something of this run may still be alive. Never hand its user to the next run:
            # exit, which takes the whole container's processes with it; Docker restarts it.
            print(json.dumps({"event": "cleanup_failed"}), flush=True)
            os._exit(70)
        reader.join(5)
        writer.join(5)
        process.stdout.close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30  # a client that stops sending cannot hold a thread

    def reply(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def do_GET(self) -> None:
        self.reply(200, {"status": "ok"}) if self.path == "/health" else self.reply(404, {})

    def do_POST(self) -> None:
        if self.path != "/run":
            return self.reply(404, {})
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self.reply(411, {"error": "Content-Length required"})
        if not 0 <= length <= MAX_REQUEST_BYTES:
            return self.reply(413, {"error": "request too large"})
        try:
            request = json.loads(self.rfile.read(length))
            timeout_s = min(max(float(request.get("timeout_s", 20)), 1.0), MAX_TIMEOUT_S)
            payload = json.dumps({"code": request["code"], "data": request["data"]}).encode()
        except (ValueError, KeyError, TypeError, AttributeError):
            return self.reply(400, {"error": "expected JSON with code and data"})
        try:
            uid = slots.get(timeout=WAIT_FOR_SLOT_S)
        except queue.Empty:
            return self.reply(503, {"error": "every slot is busy"})
        started = time.monotonic()
        try:
            status, body = run(payload, timeout_s, uid)
        except Exception as exc:  # the server itself failed: say so, stay up
            status, body = 500, {"error": type(exc).__name__}
        finally:
            slots.put(uid)
        ms = round((time.monotonic() - started) * 1000)
        print(json.dumps({"event": "run", "status": status, "ok": body.get("ok"), "ms": ms}))
        return self.reply(status, body)

    def address_string(self) -> str:  # a Unix socket peer has no address
        return "unix"

    def log_message(self, *args: object) -> None:
        pass  # health checks would fill the log; runs are logged above


class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True

    def handle_error(self, request: object, client_address: object) -> None:
        # A client that hung up is normal (the API timed out, a health check). No tracebacks.
        error = type(sys.exc_info()[1]).__name__
        print(json.dumps({"event": "request_failed", "error": error}), flush=True)


def main() -> None:
    # Only root (this server) and our group (the API) may reach the socket. The users that run
    # code belong to neither, so a run cannot ask for another run or replace the socket.
    directory = SOCKET.parent
    os.chown(directory, -1, os.getegid())
    directory.chmod(0o750)
    SOCKET.unlink(missing_ok=True)
    os.umask(0o117)  # the socket becomes 0660
    with Server(str(SOCKET), Handler) as server:
        os.umask(0o077)
        print(json.dumps({"event": "sandbox_ready", "socket": str(SOCKET)}), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
