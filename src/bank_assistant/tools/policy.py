"""Which tools exist for the assistant, and what each requires (ADR 008).

The MCP server lists its tools at runtime, but the assistant only exposes tools named here:
**deny by default**. A tool that appears on the server later, whether added by mistake, by a
compromised server or by an attacker in the middle, is ignored until someone adds it to this
reviewed table.

Approval is required if this table says so **or** if the server marks the tool as not
read-only. The two must both agree a tool is harmless before it runs without a person.
"""

from __future__ import annotations

from dataclasses import dataclass

from bank_assistant.auth.principal import Permission


@dataclass(frozen=True)
class ToolRule:
    permission: Permission
    needs_approval: bool = False


MCP_TOOL_RULES: dict[str, ToolRule] = {
    "list_services": ToolRule(Permission.MCP_TOOLS),
    "get_service_health": ToolRule(Permission.MCP_TOOLS),
    "get_transaction_stats": ToolRule(Permission.MCP_TOOLS),
    "search_tickets": ToolRule(Permission.MCP_TOOLS),
    "get_card": ToolRule(Permission.ADMIN_TOOLS),
    "get_audit_log": ToolRule(Permission.ADMIN_TOOLS),
    "block_card": ToolRule(Permission.ADMIN_TOOLS, needs_approval=True),
    "update_ticket_status": ToolRule(Permission.ADMIN_TOOLS, needs_approval=True),
}

PYTHON_TOOL = "python_analysis"
PYTHON_RULE = ToolRule(Permission.PYTHON_ANALYSIS)
