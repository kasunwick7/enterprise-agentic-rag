"""Who is asking, and what they may do (ADR 008).

The ``Principal`` is built from a verified identity (a Keycloak token from Phase 5; a dev user
until then) and travels in LangGraph's **runtime context**. Graph state is written by nodes
that act on LLM output; runtime context is set once by the caller, is read-only for nodes and
is not saved in checkpoints. So no prompt, however clever, can change the caller's role or
clearance.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from bank_assistant.knowledge.models import AccessLevel, Department


class Role(StrEnum):
    VIEWER = "viewer"
    ANALYST = "analyst"
    ADMIN = "admin"


class Permission(StrEnum):
    CHAT = "chat"
    KNOWLEDGE_SEARCH = "knowledge_search"
    PYTHON_ANALYSIS = "python_analysis"
    MCP_TOOLS = "mcp_tools"
    ADMIN_TOOLS = "admin_tools"
    OPERATE = "operate"  # system operations: resilience drills, breaker resets (admin only)


@dataclass(frozen=True)
class RolePolicy:
    permissions: frozenset[Permission]
    max_clearance: AccessLevel


# The single policy table. Changing access is a reviewed code change.
_VIEWER = frozenset({Permission.CHAT, Permission.KNOWLEDGE_SEARCH})
_ANALYST = _VIEWER | {Permission.PYTHON_ANALYSIS, Permission.MCP_TOOLS}
POLICY: dict[Role, RolePolicy] = {
    Role.VIEWER: RolePolicy(_VIEWER, AccessLevel.INTERNAL),
    Role.ANALYST: RolePolicy(_ANALYST, AccessLevel.CONFIDENTIAL),
    Role.ADMIN: RolePolicy(frozenset(Permission), AccessLevel.RESTRICTED),
}


@dataclass(frozen=True)
class Principal:
    user_id: str  # stable subject id (Keycloak "sub")
    username: str
    role: Role
    display_name: str = ""
    department: Department | None = None

    @property
    def policy(self) -> RolePolicy:
        return POLICY[self.role]

    @property
    def clearance(self) -> AccessLevel:
        return self.policy.max_clearance

    def can(self, permission: Permission) -> bool:
        return permission in self.policy.permissions

    @property
    def name(self) -> str:
        return self.display_name or self.username
