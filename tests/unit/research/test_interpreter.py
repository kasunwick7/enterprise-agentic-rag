"""The research program interpreter: what it runs, what it refuses, and how it stops."""

from __future__ import annotations

from typing import Any

import pytest

from bank_assistant.errors import ToolInputError
from bank_assistant.research.interpreter import MAX_CODE_CHARS, check_program, run_program


def api() -> dict[str, Any]:
    notes: list[str] = []
    return {"note": notes.append, "items": lambda: [{"a": 2}, {"a": 1}], "_notes": notes}


async def run(code: str, **kw: Any) -> Any:
    return await run_program(code, api(), timeout_s=kw.pop("timeout_s", 3), **kw)


async def test_ordinary_programs_run() -> None:
    result = await run(
        "rows = items()\n"
        "best = sorted(rows, key=lambda r: r.get('a'))\n"
        "names = ', '.join([str(r['a']) for r in best])\n"
        "total = sum([r['a'] for r in rows]) * 2 + 1\n"
        "print(names, total, f'{total / 3:.1f}', 2 ** 3)\n"
    )
    assert result.error is None
    assert result.output.strip() == "1, 2 7 2.3 8"
    assert {"rows", "best", "names", "total"} <= set(result.variables)
    assert "_mul" not in result.variables  # the rewrite helpers stay hidden


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        ("import os", "Import"),
        ("from os import path", "ImportFrom"),
        ("def f():\n    pass", "FunctionDef"),
        ("class A:\n    pass", "ClassDef"),
        ("while True:\n    pass", "While"),
        ("try:\n    x = 1\nexcept Exception:\n    pass", "Try"),
        ("with open('x') as f:\n    pass", "With"),
        ("x = ().__class__", "__class__"),
        ("x = items.__globals__", "__globals__"),
        ("_x = 1", "_x"),
        ("open('secrets.txt')", "open"),
        ("getattr(items, 'x')", "getattr"),
        ("eval('1')", "eval"),
        ("x = 'a'.encode()", "encode"),
        ("x = f'{1:>999999999}'", "simple number formats"),
        ("x = 1 << 100", "operator"),
        ("x = [1]\nx *= 5", "instead of"),
    ],
)
def test_refused_constructs(code: str, reason: str) -> None:
    with pytest.raises(ToolInputError, match=reason):
        check_program(code, {"items", "note"})


def test_overlong_and_invalid_programs_are_refused() -> None:
    with pytest.raises(ToolInputError, match="longer than"):
        check_program("x = 1\n" * (MAX_CODE_CHARS // 4), set())
    with pytest.raises(ToolInputError, match="syntax error"):
        check_program("for x in", set())


def test_calling_a_local_lambda_is_allowed() -> None:
    check_program("key = lambda r: r\nkey(1)", set())


@pytest.mark.parametrize(
    "code",
    [
        "x = [0] * 10**9",
        "x = 'a' * 200000",
        "x = 10 ** 1000",
        "x = list(range(10**9))",
        "x = [1]\nfor i in range(40):\n    x = x + x",
        "x = [1]\nfor i in range(40):\n    x.extend(x)",
    ],
)
async def test_values_cannot_grow_without_bound(code: str) -> None:
    result = await run(code)
    assert result.error is not None
    assert "too large" in result.error or "limited" in result.error


async def test_long_loops_are_stopped_by_the_step_budget() -> None:
    result = await run("n = 0\nfor i in range(10000):\n    n = n + 1", max_steps=500)
    assert result.error == "the program ran too long and was stopped"
    assert result.steps == 501


async def test_nested_comprehension_hits_the_step_budget() -> None:
    result = await run("x = [[i, j] for i in range(10000) for j in range(10000)]", max_steps=5000)
    assert result.error == "the program ran too long and was stopped"


async def test_runtime_errors_are_reported_not_raised() -> None:
    result = await run("x = items()[5]")
    assert result.error is not None
    assert result.error.startswith("IndexError")


async def test_output_is_truncated() -> None:
    result = await run("for i in range(3000):\n    print('line', i)")
    assert result.output.endswith("(output truncated)")
