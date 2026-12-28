"""MCP client: discover the enterprise server's tools and call them.

One short connection per call: the server is stateless (``stateless_http``), so there is no
session to keep, and a restarted or replaced server is picked up on the next call. The tool
catalog is cached and refreshed every ``catalog_ttl_s``.

Failures never crash a turn. An unreachable server means "no enterprise tools right now": the
catalog comes back empty (or stale), calls fail with ``MCPError``, the agent reports the gap.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, cast

from mcp.client.client import Client
from mcp.server.mcpserver import MCPServer
from mcp_types import RequestParamsMeta

from bank_assistant.auth.actor import META_KEY
from bank_assistant.errors import MCPError
from bank_assistant.logging_setup import get_logger
from bank_assistant.tools.models import ToolSpec
from bank_assistant.tools.policy import MCP_TOOL_RULES

log = get_logger(__name__)

McpTarget = str | MCPServer  # a URL, or a server object (in-memory, for tests)


def clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Make a pydantic-generated JSON schema acceptable to every provider's tool API.

    Gemini, for one, rejects ``title``, ``$defs``-style references and ``anyOf`` unions with
    ``null``; an optional argument is simply one that is not in ``required``.
    """

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "anyOf" in node:
                options = [o for o in node["anyOf"] if o.get("type") != "null"]
                if len(options) == 1:
                    merged = {**{k: v for k, v in node.items() if k != "anyOf"}, **options[0]}
                    return walk(merged)
            return {
                k: walk(v)
                for k, v in node.items()
                if k not in ("title", "$schema", "additionalProperties", "default")
            }
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    cleaned: dict[str, Any] = walk(schema)
    cleaned.setdefault("type", "object")
    cleaned.setdefault("properties", {})
    return cleaned


class McpToolSource:
    def __init__(self, target: McpTarget, *, timeout_s: float, catalog_ttl_s: float) -> None:
        self.target = target
        self.timeout_s = timeout_s
        self.catalog_ttl_s = catalog_ttl_s
        self._catalog: list[ToolSpec] = []
        self._fetched_at = float("-inf")
        self._lock = asyncio.Lock()
        self.available = False

    async def specs(self) -> list[ToolSpec]:
        async with self._lock:
            if time.monotonic() - self._fetched_at < self.catalog_ttl_s:
                return self._catalog
            try:
                async with asyncio.timeout(self.timeout_s), Client(self.target) as client:
                    listed = await client.list_tools()
            except Exception as exc:
                self.available = False
                # Retry soon, not after a whole TTL: the server may just be starting.
                self._fetched_at = time.monotonic() - self.catalog_ttl_s + 15
                log.warning("mcp_catalog_failed", error=f"{type(exc).__name__}: {exc}"[:300])
                return self._catalog
            catalog = []
            for tool in listed.tools:
                rule = MCP_TOOL_RULES.get(tool.name)
                if rule is None:
                    log.warning("mcp_tool_ignored", tool=tool.name, reason="not in policy")
                    continue
                read_only = bool(tool.annotations and tool.annotations.read_only_hint)
                catalog.append(
                    ToolSpec(
                        name=tool.name,
                        title=(tool.annotations.title if tool.annotations else None)
                        or tool.title
                        or tool.name.replace("_", " ").capitalize(),
                        description=(tool.description or "").strip(),
                        parameters=clean_schema(tool.input_schema),
                        permission=rule.permission,
                        needs_approval=rule.needs_approval or not read_only,
                        source="mcp",
                    )
                )
            self._catalog, self._fetched_at, self.available = catalog, time.monotonic(), True
            log.info("mcp_catalog_loaded", tools=[t.name for t in catalog])
            return catalog

    async def ping(self) -> None:
        """Health check: a fresh connection and tool listing (bypasses the catalog cache)."""
        async with asyncio.timeout(self.timeout_s), Client(self.target) as client:
            await client.list_tools()

    async def call(self, name: str, arguments: dict[str, Any], actor_token: str) -> tuple[str, Any]:
        """Return (text for the LLM, structured result). Tool-level failures (forbidden,
        invalid arguments, unknown card) come back as ``MCPError`` with the server's message."""
        try:
            async with asyncio.timeout(self.timeout_s), Client(self.target) as client:
                meta = cast(RequestParamsMeta, {META_KEY: actor_token})
                result = await client.call_tool(name, arguments, meta=meta)
        except TimeoutError as exc:
            raise MCPError(f"{name} timed out after {self.timeout_s:.0f} s") from exc
        except Exception as exc:
            raise MCPError(f"{name} failed: {type(exc).__name__}: {exc}"[:300]) from exc
        text = "\n".join(getattr(c, "text", "") for c in result.content).strip()
        if result.is_error:
            raise MCPError(text or f"{name} failed", user_message=text or None)
        structured = result.structured_content
        if isinstance(structured, dict) and set(structured) == {"result"}:
            structured = structured["result"]  # list results are wrapped by the SDK
        return (json.dumps(structured, default=str) if structured is not None else text), structured
