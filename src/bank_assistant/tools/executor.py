"""The tool executor: the one place a tool runs, and the second RBAC check (ADR 008).

The LLM is only *shown* the tools the user's role allows. That is the first check, and a
weak one: a model can still name a tool it was not given (from memory, from a prompt
injection). So before anything runs, the executor checks again, from the policy table and the
caller's ``Principal`` (runtime context), never from anything the LLM wrote. A refused call
becomes a failed ``ToolResult``, which the agent and the UI can see, not an exception.

It also enforces approval: a tool that needs one runs only with ``approved=True``, which only
the approval node passes, after a person said yes.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from bank_assistant.auth.actor import approval_digest, sign_actor
from bank_assistant.auth.principal import Principal
from bank_assistant.config import ToolSettings
from bank_assistant.errors import AppError
from bank_assistant.guardrails.screening import report_quarantine, screen_text
from bank_assistant.logging_setup import get_logger
from bank_assistant.tools.mcp_client import McpToolSource
from bank_assistant.tools.models import ToolResult, ToolSpec
from bank_assistant.tools.policy import PYTHON_RULE, PYTHON_TOOL
from bank_assistant.tools.sandbox import ALLOWED_MODULES, Sandbox

log = get_logger(__name__)

PYTHON_SPEC = ToolSpec(
    name=PYTHON_TOOL,
    title="Python analysis",
    description=(
        "Run a short Python program to analyse data returned by earlier tool calls in this "
        "conversation turn: totals, averages, rates, comparisons, rankings, trends. The "
        'results are in a dict named `data`, keyed by result id: data["T1"] is the result '
        "of tool call T1 (lists and dicts, as returned). Print what you want to report; only "
        "printed output comes back. Allowed imports: " + ", ".join(sorted(ALLOWED_MODULES)) + ". "
        "No files, network or system access."
    ),
    parameters={
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python source code to run"},
        },
        "required": ["code"],
    },
    permission=PYTHON_RULE.permission,
    source="sandbox",
)


class ToolExecutor:
    def __init__(
        self,
        settings: ToolSettings,
        *,
        mcp: McpToolSource | None = None,
        sandbox: Sandbox | None = None,
    ) -> None:
        self.settings = settings
        self.mcp = mcp
        self.sandbox = sandbox
        secret = settings.mcp.actor_secret
        self._secret = secret.get_secret_value() if secret else None

    async def catalog(self, principal: Principal) -> list[ToolSpec]:
        """The tools this user may use right now (unreachable sources contribute nothing)."""
        if not self.settings.enabled:
            return []
        specs: list[ToolSpec] = []
        if self.mcp is not None and self._secret is not None:
            specs.extend(await self.mcp.specs())
        if self.sandbox is not None:
            specs.append(PYTHON_SPEC)
        return [s for s in specs if principal.can(s.permission)]

    async def spec(self, principal: Principal, name: str) -> ToolSpec | None:
        return next((s for s in await self.catalog(principal) if s.name == name), None)

    async def execute(
        self,
        principal: Principal,
        name: str,
        args: dict[str, Any],
        *,
        result_id: str,
        request_id: str,
        step: int,
        prior: list[ToolResult],
        approved: bool = False,
    ) -> ToolResult:
        started = time.perf_counter()

        def done(
            ok: bool, output: str = "", data: Any = None, error: str | None = None
        ) -> ToolResult:
            if len(output) > self.settings.max_result_chars:
                output = output[: self.settings.max_result_chars] + " ... (truncated)"
            held = None
            if ok and output:
                output, held = screen_text(output, f"{result_id} {name}")
                if held is not None:
                    data = None  # the structured copy carries the same text
                    report_quarantine("tool_agent", [held])
            return ToolResult(
                id=result_id,
                tool=name,
                title=spec.title if spec else name,
                args=args,
                ok=ok,
                output=output,
                data=data,
                error=error,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
                approval="approved" if approved else "not_needed",
                step=step,
                quarantined=held is not None,
            )

        spec = await self.spec(principal, name)
        if spec is None:  # unknown, or not allowed for this role: the same answer for both
            log.warning("tool_refused", tool=name, role=principal.role.value)
            return done(False, error=f"tool {name!r} is not available to role {principal.role}")
        if spec.needs_approval and not approved:
            return done(False, error="this action needs a person's approval first")
        try:
            if spec.source == "sandbox":
                assert self.sandbox is not None  # noqa: S101 - catalog only lists it if present
                data = {r.id: r.data for r in prior if r.ok and r.data is not None}
                result = await self.sandbox.run(str(args.get("code", "")), data)
                if not result.ok:
                    return done(False, output=result.stdout, error=result.error or "failed")
                return done(True, output=result.stdout or "(no output)")
            assert self.mcp is not None  # noqa: S101 - catalog only lists MCP tools if set
            assert self._secret is not None  # noqa: S101
            token = sign_actor(
                principal,
                self._secret,
                request_id=request_id,
                approved=approval_digest(name, args) if approved else None,
            )
            text, data = await self.mcp.call(name, args, token)
            return done(True, output=text, data=data)
        except AppError as exc:
            log.info("tool_failed", tool=name, code=exc.code, error=exc.detail[:200])
            return done(
                False,
                error=exc.user_message
                if exc.user_message != exc.default_user_message
                else exc.detail,
            )
        except (TimeoutError, asyncio.CancelledError):
            raise
        except Exception as exc:
            log.exception("tool_crashed", tool=name)
            return done(False, error=f"{type(exc).__name__}")


def describe_args(args: dict[str, Any], limit: int = 160) -> str:
    """Arguments as one short line, for the activity panel and the approval card."""
    text = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in args.items() if k != "code")
    if "code" in args:
        text = (text + ", " if text else "") + f"code: {len(str(args['code']).splitlines())} lines"
    return text if len(text) <= limit else text[: limit - 1] + "…"
