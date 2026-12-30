"""MCP tools over the enterprise store.

Every tool starts by verifying the caller's actor token (auth/actor.py) and checking the
role's permission itself. The assistant also filters tools by role, but this server doesn't
rely on that: it is a separate trust boundary.

Write tools (``block_card``, ``update_ticket_status``) also need a human approval bound to
their exact arguments, and record every attempt in the audit log, allowed or not.

Tool descriptions are written for the LLM that picks the tool: say what it returns and when
to use it. ``ToolAnnotations`` tell clients which tools only read and which change data.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from bank_assistant.auth.actor import META_KEY, Actor, verify_actor
from bank_assistant.auth.principal import POLICY, Permission
from bank_assistant.errors import AuthenticationError
from bank_assistant.logging_setup import get_logger
from bank_assistant.mcp_server.data import CHANNELS, SERVICES, EnterpriseStore

log = get_logger(__name__)

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False)
MAX_RANGE_DAYS = 92
ServiceName = Literal[
    "payment-gateway",
    "instant-payments-hub",
    "card-auth-service",
    "identity-service",
    "internet-banking-web",
    "fraud-scoring",
]
Channel = Literal["mobile", "internet", "branch", "api"]
TicketStatus = Literal["open", "in_progress", "resolved", "closed"]
Priority = Literal["P1", "P2", "P3", "P4"]


def build_server(store: EnterpriseStore, actor_secret: str) -> MCPServer:
    mcp = MCPServer(
        name="helix-enterprise",
        title="Helix Commercial Bank enterprise data",
        version="1.0.0",
        instructions=(
            "Operational data of Helix Commercial Bank (fictional): service health, daily "
            "transaction statistics, ITSM tickets, cards and the admin audit log."
        ),
    )

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)  # type: ignore[untyped-decorator]
    async def health(_: Request) -> JSONResponse:
        """For the container's health check: the process answers. No data, so no actor token."""
        return JSONResponse({"status": "ok"})

    def authorize(ctx: Context, permission: Permission) -> Actor:
        meta = ctx.request_context.meta or {}
        token = meta.get(META_KEY)
        if not isinstance(token, str):
            raise ToolError("unauthenticated: no actor token")
        try:
            actor = verify_actor(token, actor_secret)
        except AuthenticationError as exc:
            raise ToolError("unauthenticated: invalid actor token") from exc
        if permission not in POLICY[actor.role].permissions:
            log.warning("mcp_forbidden", user_id=actor.user_id, role=actor.role, needs=permission)
            raise ToolError(f"forbidden: role {actor.role.value} may not use this tool")
        return actor

    def approved_write(ctx: Context, tool: str, arguments: dict[str, Any], target: str) -> Actor:
        actor = authorize(ctx, Permission.ADMIN_TOOLS)
        ok = actor.may_run(tool, arguments)
        store.audit(actor.user_id, actor.role.value, tool, target, str(arguments), approved=ok)
        if not ok:
            raise ToolError("approval required: this action must be approved by a person first")
        return actor

    # --- reads: analysts and admins ------------------------------------------------------------

    @mcp.tool(annotations=READ)
    def list_services(ctx: Context) -> list[dict[str, Any]]:
        """List the bank's core services with owner team, tier, current status, 30-day
        availability, p95 latency, error rate and last incident id. Use for "is anything
        down", "which services are degraded" or an overview of platform health."""
        authorize(ctx, Permission.MCP_TOOLS)
        return store.services()

    @mcp.tool(annotations=READ)
    def get_service_health(service: ServiceName, ctx: Context) -> dict[str, Any]:
        """Current health of one service: status, availability, latency, error rate, last
        incident and its open tickets."""
        authorize(ctx, Permission.MCP_TOOLS)
        row = store.service(service)
        if row is None:
            raise ToolError(f"unknown service {service!r}")
        row["open_tickets"] = [
            {k: t[k] for k in ("ticket_id", "title", "priority", "status")}
            for t in store.tickets(service=service, limit=50)
            if t["status"] in ("open", "in_progress")
        ]
        return row

    @mcp.tool(annotations=READ)
    def get_transaction_stats(
        date_from: Annotated[str, Field(description="first day, YYYY-MM-DD")],
        date_to: Annotated[str, Field(description="last day, YYYY-MM-DD (at most 92 days)")],
        ctx: Context,
        service: ServiceName | None = None,
        channel: Channel | None = None,
    ) -> dict[str, Any]:
        """Daily transaction volume, failed transactions and failure rate per service, for a
        date range (all channels combined unless one is given). Returns the daily rows plus
        totals. Use for failure trends, peaks such as salary days, or the impact of an
        incident on a given date."""
        authorize(ctx, Permission.MCP_TOOLS)
        try:
            start, end = dt.date.fromisoformat(date_from), dt.date.fromisoformat(date_to)
        except ValueError as exc:
            raise ToolError("dates must be YYYY-MM-DD") from exc
        if end < start:
            raise ToolError("date_to is before date_from")
        if (end - start).days >= MAX_RANGE_DAYS:
            raise ToolError(f"the range may cover at most {MAX_RANGE_DAYS} days")
        rows = store.transaction_stats(start, end, service, channel)
        volume = sum(r["volume"] for r in rows)
        failed = sum(r["failed"] for r in rows)
        worst = max(rows, key=lambda r: r["failure_rate_pct"], default=None)
        return {
            "rows": rows,
            "totals": {
                "volume": volume,
                "failed": failed,
                "failure_rate_pct": round(100 * failed / volume, 3) if volume else 0.0,
                "worst_day": worst,
            },
            "currency": "LKR",
            "channels": channel or ", ".join(CHANNELS),
        }

    @mcp.tool(annotations=READ)
    def search_tickets(
        ctx: Context,
        status: TicketStatus | None = None,
        service: ServiceName | None = None,
        priority: Priority | None = None,
        limit: Annotated[int, Field(ge=1, le=50)] = 10,
    ) -> list[dict[str, Any]]:
        """ITSM tickets (change and service requests), newest first, optionally filtered by
        status, service and priority. Post-incident actions link to their incident id."""
        authorize(ctx, Permission.MCP_TOOLS)
        return store.tickets(status=status, service=service, priority=priority, limit=limit)

    # --- admin ---------------------------------------------------------------------------------

    @mcp.tool(annotations=READ)
    def get_card(
        card_id: Annotated[str, Field(pattern=r"^CARD-\d{5}$", description="e.g. CARD-10007")],
        ctx: Context,
    ) -> dict[str, Any]:
        """A card's product, status, limit, masked number and pseudonymous customer
        reference. Administrators only."""
        authorize(ctx, Permission.ADMIN_TOOLS)
        card = store.card(card_id)
        if card is None:
            raise ToolError(f"unknown card {card_id}")
        return card

    @mcp.tool(annotations=READ)
    def get_audit_log(
        ctx: Context, limit: Annotated[int, Field(ge=1, le=100)] = 20
    ) -> list[dict[str, Any]]:
        """Recent administrative actions (who, what, when, approved or refused), newest
        first. Administrators only."""
        authorize(ctx, Permission.ADMIN_TOOLS)
        return store.audit_log(limit)

    @mcp.tool(annotations=WRITE)
    def block_card(
        card_id: Annotated[str, Field(pattern=r"^CARD-\d{5}$")],
        reason: Annotated[str, Field(min_length=5, max_length=300)],
        ctx: Context,
    ) -> dict[str, Any]:
        """Block a card immediately (for suspected fraud or a lost card). Changes data:
        needs a person's approval. Administrators only."""
        arguments = {"card_id": card_id, "reason": reason}
        actor = approved_write(ctx, "block_card", arguments, card_id)
        card = store.card(card_id)
        if card is None:
            raise ToolError(f"unknown card {card_id}")
        if card["status"] == "blocked":
            return {"card_id": card_id, "status": "blocked", "changed": False}
        store.set_card_status(card_id, "blocked")
        log.info("card_blocked", card_id=card_id, by=actor.user_id, request_id=actor.request_id)
        return {"card_id": card_id, "status": "blocked", "changed": True, "reason": reason}

    @mcp.tool(annotations=WRITE)
    def update_ticket_status(
        ticket_id: Annotated[str, Field(pattern=r"^(CHG|REQ)-\d{4}$")],
        status: TicketStatus,
        note: Annotated[str, Field(min_length=3, max_length=300)],
        ctx: Context,
    ) -> dict[str, Any]:
        """Change an ITSM ticket's status, with a note. Changes data: needs a person's
        approval. Administrators only."""
        arguments = {"ticket_id": ticket_id, "status": status, "note": note}
        approved_write(ctx, "update_ticket_status", arguments, ticket_id)
        ticket = store.ticket(ticket_id)
        if ticket is None:
            raise ToolError(f"unknown ticket {ticket_id}")
        store.set_ticket_status(ticket_id, status)
        return {"ticket_id": ticket_id, "previous_status": ticket["status"], "status": status}

    _ = SERVICES  # the service names above mirror data.SERVICES
    return mcp
