"""Shared builders: a seeded enterprise store, the MCP server in memory, an executor."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from pydantic import SecretStr

from bank_assistant.config import McpSettings, ToolSettings
from bank_assistant.mcp_server.data import EnterpriseStore
from bank_assistant.mcp_server.server import build_server
from bank_assistant.resilience.guard import Resilience
from bank_assistant.tools.executor import ToolExecutor
from bank_assistant.tools.mcp_client import McpTarget, McpToolSource
from bank_assistant.tools.sandbox import Sandbox
from tests.fakes import FakeSandbox

SECRET = "test-actor-secret-0123456789abcdef"
TODAY = dt.date(2026, 12, 27)


def store(tmp_path: Path) -> EnterpriseStore:
    return EnterpriseStore(tmp_path / "enterprise.sqlite", today=TODAY)


def tool_settings(**overrides: object) -> ToolSettings:
    return ToolSettings(mcp=McpSettings(actor_secret=SecretStr(SECRET), timeout_s=5), **overrides)


def executor(
    tmp_path: Path,
    *,
    sandbox: Sandbox | None = None,
    target: McpTarget | None = None,
    settings: ToolSettings | None = None,
    resilience: Resilience | None = None,
) -> tuple[ToolExecutor, EnterpriseStore]:
    db = store(tmp_path)
    source = McpToolSource(
        target if target is not None else build_server(db, SECRET),
        timeout_s=5,
        catalog_ttl_s=300,
        resilience=resilience,
    )
    tools = ToolExecutor(
        settings or tool_settings(),
        mcp=source,
        sandbox=sandbox if sandbox is not None else FakeSandbox(),
    )
    return tools, db
