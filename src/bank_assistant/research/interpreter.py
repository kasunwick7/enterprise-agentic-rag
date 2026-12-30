"""Run the research agent's exploration program: a tiny, checked subset of Python.

Unlike the analysis sandbox (tools/sandbox.py, a container), this runs in-process, which ADR 006
accepts because the program can only *orchestrate* the workspace API: it computes nothing that
needs libraries, and everything it can call is already bound to the caller's permissions.
The program is still untrusted, so:

- **Allow-listed syntax.** Assignments, ``for``/``if``, comprehensions, f-strings, calls and
  lambdas (for ``sorted(key=...)``). No imports, function or class definitions, ``while``,
  ``try``, ``with``, ``global``, ``del`` or ``await``.
- **Allow-listed names and attributes.** Calls go to the workspace API or a short list of
  builtins. Attributes are limited to a few safe methods of str/list/dict (``.items()``,
  ``.lower()``...), and nothing starting with ``_``: there is no way to reach ``__class__``,
  ``__globals__`` or a module.
- **Bounded run.** A trace hook counts executed lines and checks a deadline. A loop that runs
  too long is stopped from inside the thread, which a thread cannot do otherwise.
- **Bounded memory.** One line can still allocate gigabytes (``[0] * 10**9``,
  ``list(range(10**9))``, ``f"{x:>999999999}"``), or a loop can double a value each step. So
  ``+``, ``*``, ``**`` and every method call are rewritten to helpers that check the size of
  what they build, ``range`` is capped, and format specs are limited to simple number formats.
  (Comprehensions are covered by the step counter: every loop iteration is a trace event.)
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import contextlib
import io
import re
import sys
import time
from dataclasses import dataclass, field
from types import FrameType
from typing import Any

from bank_assistant.errors import ToolInputError, ToolTimeoutError

MAX_CODE_CHARS = 4000
MAX_STEPS = 50_000  # executed lines
MAX_OUTPUT_CHARS = 4000

_ALLOWED_NODES = (
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.If, ast.Pass,
    ast.Break, ast.Continue, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp,
    ast.comprehension, ast.Subscript, ast.Slice, ast.Attribute, ast.Call, ast.keyword,
    ast.Starred, ast.JoinedStr, ast.FormattedValue, ast.IfExp, ast.Compare, ast.BoolOp,
    ast.BinOp, ast.UnaryOp, ast.Lambda, ast.arguments, ast.arg, ast.operator, ast.boolop,
    ast.cmpop, ast.unaryop, ast.expr_context,
)  # fmt: skip
SAFE_METHODS = frozenset(
    {
        # dict
        "items", "keys", "values", "get",
        # list
        "append", "extend", "count", "index",
        # str
        "lower", "upper", "title", "strip", "split", "join", "startswith", "endswith",
        "replace",
    }
)  # fmt: skip
SAFE_BUILTINS: dict[str, Any] = {
    name: getattr(builtins, name)
    for name in (
        "len", "sorted", "reversed", "min", "max", "sum", "any", "all", "enumerate",
        "zip", "set", "list", "dict", "tuple", "str", "int", "float", "bool", "round", "abs",
        "print", "isinstance",
    )
}  # fmt: skip


MAX_SEQUENCE = 10_000  # longest list/tuple/dict/set an operation may build
MAX_STRING = 100_000  # longest string
_FORMAT_SPEC = re.compile(r"^[<>^]?[,_]?\d{0,2}(\.\d{1,2})?[fd%]?$")


def _range(*args: int) -> range:
    r = range(*args)
    if len(r) > MAX_SEQUENCE:
        raise ToolInputError(f"range is limited to {MAX_SEQUENCE} items")
    return r


def _too_big(size: int, sample: Any) -> bool:
    return size > (MAX_STRING if isinstance(sample, str) else MAX_SEQUENCE)


def _checked(value: Any) -> Any:
    if isinstance(value, (str, list, tuple, dict, set)) and _too_big(len(value), value):
        raise ToolInputError("that operation would build too large a value")
    return value


def _mul(a: Any, b: Any) -> Any:
    for seq, n in ((a, b), (b, a)):
        if (
            isinstance(seq, (str, list, tuple))
            and isinstance(n, int)
            and _too_big(len(seq) * n, seq)
        ):
            raise ToolInputError("that repetition would build too large a value")
    return a * b


def _add(a: Any, b: Any) -> Any:
    if (
        isinstance(a, (str, list, tuple))
        and isinstance(b, type(a))
        and _too_big(len(a) + len(b), a)
    ):
        raise ToolInputError("that operation would build too large a value")
    return a + b


def _method(obj: Any, name: str, *args: Any, **kwargs: Any) -> Any:
    if name not in SAFE_METHODS or name.startswith("_"):
        raise ToolInputError(f"method {name!r} is not allowed")
    result = getattr(obj, name)(*args, **kwargs)
    _checked(obj)  # in-place growth (append/extend)
    return _checked(result)


def _pow(a: Any, b: Any) -> Any:
    if isinstance(b, (int, float)) and abs(b) > 64:
        raise ToolInputError("exponents are limited to 64")
    return a**b


SAFE_BUILTINS["range"] = _range
_HELPERS = {"_mul": _mul, "_pow": _pow, "_add": _add, "_method": _method}


class _CheckedArithmetic(ast.NodeTransformer):
    """``a * b`` -> ``_mul(a, b)``, ``a + b`` -> ``_add(a, b)``, ``x.m(...)`` ->
    ``_method(x, "m", ...)`` (after validation, so the program itself still cannot name the
    helpers)."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.func, ast.Attribute):
            return node
        target = node.func
        call = ast.Call(
            ast.Name("_method", ast.Load()),
            [target.value, ast.Constant(target.attr), *node.args],
            node.keywords,
        )
        return ast.copy_location(call, node)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        helper = {ast.Mult: "_mul", ast.Pow: "_pow", ast.Add: "_add"}.get(type(node.op))
        if helper is None:
            return node
        call = ast.Call(ast.Name(helper, ast.Load()), [node.left, node.right], [])
        return ast.copy_location(call, node)

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, (ast.Mult, ast.Pow, ast.Add)):
            raise ToolInputError("use x = x + y instead of +=, *= or **=")
        return node


def check_program(code: str, api_names: set[str]) -> ast.Module:
    if len(code) > MAX_CODE_CHARS:
        raise ToolInputError(f"the program is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise ToolInputError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ToolInputError(f"{type(node).__name__} is not allowed in a research program")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise ToolInputError(f"name {node.id!r} is not allowed")
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.LShift, ast.MatMult)):
            raise ToolInputError("that operator is not allowed")
        if isinstance(node, ast.FormattedValue) and node.format_spec is not None:
            spec = node.format_spec
            text = (
                "".join(str(v.value) for v in spec.values if isinstance(v, ast.Constant))
                if isinstance(spec, ast.JoinedStr)
                and all(isinstance(v, ast.Constant) for v in spec.values)
                else None
            )
            if text is None or not _FORMAT_SPEC.match(text):
                raise ToolInputError("only simple number formats such as {x:.1f} are allowed")
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_") or node.attr not in SAFE_METHODS
        ):
            raise ToolInputError(f"attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            name = node.func.id
            # Calling a variable that holds a lambda is fine; anything else is unknown.
            known = name in api_names or name in SAFE_BUILTINS or _assigned(tree, name)
            if not known:
                raise ToolInputError(f"unknown function {name!r}")
    checked = _CheckedArithmetic().visit(tree)
    module: ast.Module = ast.fix_missing_locations(checked)
    return module


def _assigned(tree: ast.Module, name: str) -> bool:
    return any(
        isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Store)
        for n in ast.walk(tree)
    )


@dataclass
class RunResult:
    output: str = ""
    error: str | None = None
    steps: int = 0
    duration_ms: float = 0.0
    variables: list[str] = field(default_factory=list)


class _Budget(Exception):
    pass


def _execute(tree: ast.Module, api: dict[str, Any], max_steps: int, deadline: float) -> RunResult:
    steps = 0

    def tracer(frame: FrameType, event: str, arg: Any) -> Any:
        nonlocal steps
        if frame.f_code.co_filename != "<research>":
            return None  # only count the program's own lines, not the API's
        if event == "line":
            steps += 1
            if steps > max_steps or time.monotonic() > deadline:
                raise _Budget
        return tracer

    scope: dict[str, Any] = {"__builtins__": SAFE_BUILTINS, **_HELPERS, **api}
    out = io.StringIO()
    started = time.monotonic()
    code = compile(tree, "<research>", "exec")
    error: str | None = None
    sys.settrace(tracer)
    try:
        with contextlib.redirect_stdout(out):
            exec(code, scope)  # noqa: S102 - checked program, restricted scope (see module doc)
    except _Budget:
        error = "the program ran too long and was stopped"
    except ToolInputError as exc:
        error = exc.detail
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        sys.settrace(None)
    text = out.getvalue()
    if len(text) > MAX_OUTPUT_CHARS:
        text = text[:MAX_OUTPUT_CHARS] + "\n... (output truncated)"
    names = [k for k in scope if k not in api and k not in _HELPERS and k != "__builtins__"]
    return RunResult(text, error, steps, (time.monotonic() - started) * 1000, names)


async def run_program(
    code: str, api: dict[str, Any], *, timeout_s: float, max_steps: int = MAX_STEPS
) -> RunResult:
    """Check, then run in a worker thread (``search`` blocks on the event loop meanwhile)."""
    tree = check_program(code, set(api))
    deadline = time.monotonic() + timeout_s
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(_execute, tree, api, max_steps, deadline), timeout_s + 5
        )
    except TimeoutError as exc:  # a blocking API call outlived the deadline
        raise ToolTimeoutError(f"research program exceeded {timeout_s:.0f} s") from exc
