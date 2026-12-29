"""Sandbox entry point: read {"code": ..., "data": ...} as JSON on stdin, run the code with
``data`` and a small set of libraries pre-imported, print a JSON result on stdout.

Runs inside the container only. The host already validated the code (tools/sandbox.py);
this adds a restricted set of builtins, so even code that slipped past the checks finds no
``open``, ``__import__`` beyond the allowed modules, ``eval`` or ``exec``.
"""

import builtins
import contextlib
import io
import json
import sys
import traceback

ALLOWED_MODULES = {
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
SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in [
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "divmod",
        "enumerate",
        "filter",
        "float",
        "format",
        "frozenset",
        "int",
        "isinstance",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "pow",
        "print",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "slice",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "ZeroDivisionError",
        "Exception",
    ]
}


def _import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".")[0] not in ALLOWED_MODULES or level:
        raise ImportError(f"import of {name!r} is not allowed")
    return __import__(name, globals, locals, fromlist, level)


def main() -> None:
    request = json.loads(sys.stdin.read())
    scope = {"__builtins__": {**SAFE_BUILTINS, "__import__": _import}, "data": request["data"]}
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            exec(compile(request["code"], "<analysis>", "exec"), scope)  # noqa: S102
        result = {"ok": True, "stdout": out.getvalue()}
    except Exception as exc:
        tb = traceback.format_exception_only(type(exc), exc)[-1].strip()
        result = {"ok": False, "stdout": out.getvalue(), "error": tb}
    sys.stdout.write(json.dumps(result))


main()
