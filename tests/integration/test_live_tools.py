"""Live tools: real LLMs, the MCP server over HTTP (``uv run bank-mcp``), the Docker sandbox.

Run with ``pytest -m integration``; needs the MCP server running and the sandbox image built.
"""

from __future__ import annotations

import pytest

from bank_assistant.auth.principal import Principal, Role
from bank_assistant.config import MemorySettings, get_settings
from bank_assistant.graph.assistant import open_assistant
from bank_assistant.graph.service import ApprovalEvent, FinalEvent

pytestmark = pytest.mark.integration

ANALYST = Principal(user_id="it-analyst", username="it-analyst", role=Role.ANALYST)
ADMIN = Principal(user_id="it-admin", username="it-admin", role=Role.ADMIN)


async def test_analyst_question_uses_live_data_and_documents() -> None:
    settings = get_settings().model_copy(update={"memory": MemorySettings(checkpointer="memory")})
    async with open_assistant(settings) as service:
        events = [
            e
            async for e in service.stream_turn(
                ANALYST,
                "it-tools-1",
                "On which day in the last week of January 2026 did the payment gateway have "
                "its highest transaction failure rate, and what caused it?",
            )
        ]
    final = next(e for e in events if isinstance(e, FinalEvent))
    assert any(r.tool == "get_transaction_stats" and r.ok for r in final.tool_results)
    assert final.answer.tool_citations
    assert final.answer.unknown_markers == []
    # The data puts the spike on the day of INC-2026-0004; the model may write it either way.
    assert "2026-01-26" in final.message or "26 January" in final.message


async def test_admin_write_waits_for_approval() -> None:
    settings = get_settings().model_copy(update={"memory": MemorySettings(checkpointer="memory")})
    async with open_assistant(settings) as service:
        first = [
            e
            async for e in service.stream_turn(
                ADMIN, "it-tools-2", "Close ticket REQ-5104 with the note: verified as resolved"
            )
        ]
        pause = first[-1]
        assert isinstance(pause, ApprovalEvent)
        assert pause.action.tool == "update_ticket_status"
        assert pause.action.args["ticket_id"] == "REQ-5104"
        resumed = [e async for e in service.resume_turn(ADMIN, "it-tools-2", approved=False)]
    final = next(e for e in resumed if isinstance(e, FinalEvent))
    assert final.tool_results[-1].approval == "rejected"
