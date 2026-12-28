"""The analysis sandbox: static checks, the restricted runner, container isolation flags."""

from __future__ import annotations

import shutil

import pytest

from bank_assistant.config import SandboxSettings
from bank_assistant.errors import ToolInputError, ToolTimeoutError
from bank_assistant.tools.sandbox import DockerSandbox, LocalSandbox, check_code

DATA = {
    "T1": {
        "rows": [
            {"day": "2026-01-28", "failed": 82, "volume": 23018},
            {"day": "2026-01-29", "failed": 786, "volume": 21445},
        ]
    }
}


@pytest.mark.parametrize(
    "code",
    [
        "import os",
        "import subprocess",
        "from socket import socket",
        "import urllib.request",
        "from . import x",
        "open('/etc/passwd').read()",
        "eval('1+1')",
        "exec('x=1')",
        "__import__('os')",
        "getattr(data, 'keys')",
        "().__class__.__mro__",
        "x = data.__class__",
        "_secret = 1",
        "import pandas as pd\npd.read_csv('/etc/passwd')",
        "import pandas as pd\npd.DataFrame().to_csv('/tmp/x')",
        "import numpy as np\nnp.load('x')",
        "def f():\n    global data",
        "x = (",  # syntax error
        "x = 1\n" * 3000,  # too long
    ],
)
def test_unsafe_code_is_refused_before_it_runs(code: str) -> None:
    with pytest.raises(ToolInputError):
        check_code(code)


@pytest.mark.parametrize(
    "code",
    [
        "import statistics\nprint(statistics.mean([1, 2, 3]))",
        "import pandas as pd\ndf = pd.DataFrame(data['T1']['rows'])\nprint(df.to_string())",
        "from collections import Counter\nprint(Counter('aab').most_common(1))",
        "rows = data['T1']['rows']\nprint(max(rows, key=lambda r: r['failed'])['day'])",
    ],
)
def test_ordinary_analysis_passes(code: str) -> None:
    check_code(code)


async def test_local_runner_computes_from_data() -> None:
    sandbox = LocalSandbox(SandboxSettings(mode="local", timeout_s=20))
    result = await sandbox.run(
        "rows = data['T1']['rows']\n"
        "worst = max(rows, key=lambda r: r['failed'] / r['volume'])\n"
        "print(worst['day'], round(100 * worst['failed'] / worst['volume'], 2))",
        DATA,
    )
    assert result.ok, result.error
    assert result.stdout.strip() == "2026-01-29 3.67"


async def test_local_runner_has_restricted_builtins() -> None:
    # Static checks are one layer; the runner itself has no ``open`` either. Bypass the
    # checks deliberately to test the second layer on its own.
    from bank_assistant.tools import sandbox as module

    original = module.check_code
    module.check_code = lambda code: None  # type: ignore[assignment]
    try:
        result = await LocalSandbox(SandboxSettings(mode="local")).run("open('x')", {})
    finally:
        module.check_code = original
    assert not result.ok
    assert "NameError" in (result.error or "")


async def test_errors_and_output_limits() -> None:
    sandbox = LocalSandbox(SandboxSettings(mode="local", max_output_chars=200))
    failed = await sandbox.run("print(1 / 0)", {})
    assert not failed.ok
    assert "ZeroDivisionError" in (failed.error or "")
    long = await sandbox.run("print('x' * 5000)", {})
    assert long.ok
    assert long.stdout.endswith("(output truncated)")
    assert len(long.stdout) < 300


async def test_runaway_code_is_stopped() -> None:
    sandbox = LocalSandbox(SandboxSettings(mode="local", timeout_s=2))
    with pytest.raises(ToolTimeoutError):
        await sandbox.run("while True:\n    pass", {})


def test_docker_isolation_flags() -> None:
    argv = DockerSandbox(SandboxSettings()).argv("helix-sbx-test")
    joined = " ".join(argv)
    for flag in (
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--user 65534:65534",
        "--pids-limit 64",
        "--memory 256m",
        "--rm",
    ):
        assert flag in joined, flag
    assert argv[-1] == "helix-sandbox:1"


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("docker") is None, reason="docker is not on PATH")
async def test_docker_sandbox_runs_pandas() -> None:
    sandbox = DockerSandbox(SandboxSettings(timeout_s=60))
    await sandbox.ping()
    result = await sandbox.run(
        "import pandas as pd\n"
        "df = pd.DataFrame(data['T1']['rows'])\n"
        "df['rate'] = df.failed / df.volume\n"
        "print(df.loc[df.rate.idxmax(), 'day'])",
        DATA,
    )
    assert result.ok, result.error
    assert result.stdout.strip() == "2026-01-29"
