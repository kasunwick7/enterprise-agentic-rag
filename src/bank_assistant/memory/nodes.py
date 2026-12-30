"""The two memory nodes of the agent graph.

    input_guard ─▶ recall_memory ─▶ supervisor ─▶ ... ─▶ output_guard ─▶ [save_memory] ─▶ ...

Both are best effort. If memory is down the turn runs exactly as it would for a new user, so
neither node has a note in the answer: only the activity panel mentions it.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any

from langgraph.runtime import Runtime

from bank_assistant.graph.context import AgentContext
from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.graph.state import AgentState
from bank_assistant.llm import ModelHandle
from bank_assistant.logging_setup import get_logger
from bank_assistant.memory.extract import MemoryExtractor, may_mention_user, reject_reason
from bank_assistant.memory.store import UserMemory

log = get_logger(__name__)
RECALL_NODE, SAVE_NODE = "recall_memory", "save_memory"


def _question(state: AgentState) -> str:
    from bank_assistant.graph.supervisor import latest_question  # avoids an import cycle

    return latest_question(state.get("messages", []))


class RecallMemory:
    def __init__(self, memory: UserMemory) -> None:
        self.memory = memory

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        user_id = runtime.context.principal.user_id
        async with asyncio.timeout(self.memory.settings.recall_timeout_s):
            recall = await self.memory.recall(user_id, _question(state))
        if recall.notes:
            # Counts, not contents: events are also logged. The user reads their notes in the UI.
            kinds = Counter(n.kind for n in recall.notes)
            emit(
                ActivityKind.MEMORY,
                RECALL_NODE,
                f"Recalled {len(recall.notes)} saved note(s) about you: "
                + ", ".join(f"{count} {kind}" for kind, count in kinds.items())
                + (" (newest ones; similarity search is down)" if recall.degraded else ""),
                notes=len(recall.notes),
                degraded=recall.degraded,
            )
        return {"memories": recall.notes}


class SaveMemory:
    def __init__(self, worker: ModelHandle, memory: UserMemory) -> None:
        self.memory = memory
        self.extractor = MemoryExtractor(worker, memory.settings.max_changes_per_turn)

    def needed(self, state: AgentState) -> bool:
        check = state.get("input_check")
        if check is not None and check.action == "refuse":
            return False  # a refused message must not leave anything behind
        return may_mention_user(_question(state))

    async def __call__(self, state: AgentState, runtime: Runtime[AgentContext]) -> dict[str, Any]:
        user_id = runtime.context.principal.user_id
        saved = deleted = 0
        rejected: list[str] = []
        async with asyncio.timeout(self.memory.settings.save_timeout_s):
            existing = await self.memory.notes(user_id)
            for change in await self.extractor.propose(_question(state), existing):
                if change.action == "delete":
                    deleted += await self.memory.delete(user_id, change.id or "")
                    continue
                if reason := reject_reason(change.text):
                    rejected.append(reason)
                    continue
                await self.memory.save(user_id, change.kind, change.text, memory_id=change.id)
                saved += 1
        if rejected:
            log.warning("memory_rejected", user_id=user_id, reasons=rejected)
        parts = [
            f"{count} {verb}"
            for count, verb in (
                (saved, "saved"),
                (deleted, "forgotten"),
                (len(rejected), f"refused ({', '.join(sorted(set(rejected)))})"),
            )
            if count
        ]
        emit(
            ActivityKind.MEMORY,
            SAVE_NODE,
            "Notes about you: " + (", ".join(parts) if parts else "nothing new to remember"),
            "completed",
            saved=saved,
            deleted=deleted,
            rejected=rejected,
        )
        return {}
