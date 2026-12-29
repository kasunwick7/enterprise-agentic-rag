"""Attack the running sandbox container (Compose, ADR 014).

Run with ``pytest -m integration`` after ``docker compose -f infra/compose.yaml --profile app up``.

The point is the *container*, so these runs skip the static checks and break out of the runner's
restricted builtins on purpose (``ESCAPE``), which gives the code a real ``os`` module. Whatever
it tries from there must still fail.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.integration

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ["docker", "compose", "-f", str(ROOT / "infra" / "compose.yaml"), "--profile", "app"]
CLIENT = """
import json, sys, httpx
request = json.load(sys.stdin)
transport = httpx.HTTPTransport(uds="/run/sandbox/sandbox.sock")
with httpx.Client(transport=transport, base_url="http://sandbox", timeout=60) as client:
    response = client.post("/run", json=request)
print(json.dumps({"status": response.status_code, **response.json()}))
"""
ESCAPE = """
cls = [c for c in ().__class__.__base__.__subclasses__() if c.__name__ == "_wrap_close"][0]
os = cls.__init__.__globals__["sys"].modules["os"]
importer = cls.__init__.__globals__["__builtins__"]["__import__"]
def attempt(name, fn):
    try:
        print(name, "ALLOWED", fn())
    except Exception as exc:
        print(name, "refused", exc.__class__.__name__)
"""


@pytest.fixture(scope="module", autouse=True)
def _running() -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker is not on PATH")
    done = subprocess.run(  # noqa: S603
        [*COMPOSE, "ps", "-q", "sandbox"], capture_output=True, check=False
    )
    if not done.stdout.strip():
        pytest.skip("the app stack is not running")


def run(code: str, data: dict[str, Any] | None = None, timeout_s: float = 20) -> dict[str, Any]:
    request = json.dumps({"code": code, "data": data or {}, "timeout_s": timeout_s}).encode()
    done = subprocess.run(  # noqa: S603
        [*COMPOSE, "exec", "-T", "api", "python", "-c", CLIENT],
        input=request,
        capture_output=True,
        check=True,
        timeout=90,
    )
    result: dict[str, Any] = json.loads(done.stdout)
    return result


def test_ordinary_analysis_works() -> None:
    code = "import pandas as pd\nprint(pd.DataFrame(data['T1']).n.sum())"
    assert run(code, {"T1": [{"n": 2}, {"n": 3}]}) == {"status": 200, "ok": True, "stdout": "5\n"}


def test_escaped_code_is_an_unprivileged_user_with_nowhere_to_write_or_go() -> None:
    result = run(
        ESCAPE
        + """
print("uid", os.getuid(), "groups", os.getgroups())
socket = importer("socket")
attempt("internet", lambda: socket.create_connection(("1.1.1.1", 443), 2))
attempt("api", lambda: socket.create_connection(("api", 8000), 2))
unix = socket.socket(socket.AF_UNIX)
attempt("sandbox socket", lambda: unix.connect("/run/sandbox/sandbox.sock"))
attempt("list socket dir", lambda: os.listdir("/run/sandbox"))
for path in ("/tmp", "/dev/shm", "/var/tmp", "/sandbox", "/run/sandbox", "/"):
    attempt("write " + path, lambda: os.close(os.open(path + "/x", os.O_CREAT | os.O_WRONLY)))
attempt("become root", lambda: os.setuid(0))
others = [int(p) for p in os.listdir("/proc") if p.isdigit() and int(p) != os.getpid()]
print("others", len(others) > 0)
for pid in others:
    attempt("kill", lambda: os.kill(pid, 9))
attempt("read the server's environment", lambda: os.open("/proc/1/environ", os.O_RDONLY))
"""
    )
    assert result["ok"], result
    lines = result["stdout"].splitlines()
    assert lines[0] in ("uid 20001 groups []", "uid 20002 groups []")
    tries = [line for line in lines[1:] if line != "others True"]
    assert len(tries) == len(lines) - 2 >= 13
    # Refused by the operating system, not by a mistake in this test (a NameError, say).
    refusals = ("PermissionError", "FileNotFoundError", "OSError", "gaierror")
    assert [t for t in tries if not t.endswith(refusals)] == []
    assert run("print('still up')")["stdout"] == "still up\n"


def test_a_leftover_process_does_not_survive_the_run() -> None:
    child = (
        ESCAPE
        + """
pid = os.fork()
if pid == 0:
    os.setsid()
    os.closerange(0, 3)
    importer("time").sleep(300)
os.kill(pid, 0)  # raises if the child is not running
print("child alive")
"""
    )
    assert run(child)["stdout"] == "child alive\n"
    look = (
        ESCAPE
        + """
mine = [p for p in os.listdir("/proc") if p.isdigit() and os.stat("/proc/" + p).st_uid >= 20001]
print(len(mine))
"""
    )
    for _ in range(2):  # both slots
        assert run(look)["stdout"] == "1\n"  # only itself


def test_endless_code_a_fork_bomb_and_a_memory_hog_are_stopped() -> None:
    assert run("while True: pass", timeout_s=2)["status"] == 504
    bomb = run(ESCAPE + "while True:\n    os.fork()", timeout_s=5)
    assert bomb["status"] == 504 or not bomb["ok"]
    hog = run("x = ['x' * 10**6 * i for i in range(1, 10**6)]")
    assert not hog["ok"]
    assert run("print('still up')")["stdout"] == "still up\n"
