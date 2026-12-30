"""Collect ratings and close the loop.

One thumbs-down travels four ways, from the fastest and narrowest effect to the slowest and
widest:

1. **The user, at once.** "Too long" or "too short" becomes a preference in that user's
   long-term memory, so their next answer already changes. It affects nobody else.
2. **The trace.** The rating is attached to the answer's LangSmith trace, so a reviewer sees the
   plan, the evidence and the prompt behind a bad answer in one place.
3. **The reviewers.** Admins see the satisfaction rate, the common reasons and the documents
   behind badly rated answers.
4. **The test suite.** ``bank-eval candidates`` exports badly rated answers as draft eval cases. A
   person writes the expected answer, and from then on the mistake is a regression test.

What does *not* happen is as deliberate: ratings never change prompts, ranking or other users'
answers by themselves. An automatic path from any user's click to everyone's answers would be a
way to poison the assistant (ADR 013).
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from collections import Counter
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langgraph.store.base import BaseStore

from bank_assistant.auth.principal import Principal
from bank_assistant.errors import AppError, MemoryStoreError
from bank_assistant.feedback.models import (
    MAX_COMMENT_CHARS,
    AnswerRecord,
    FeedbackRecord,
    FeedbackSummary,
    Rating,
    Reason,
)
from bank_assistant.graph.prompts import PROMPT_VERSION
from bank_assistant.guardrails.pii import mask_pii
from bank_assistant.guardrails.text import normalize
from bank_assistant.logging_setup import get_logger
from bank_assistant.memory.store import UserMemory, user_key
from bank_assistant.resilience.guard import Dependency

log = get_logger(__name__)

NAMESPACE = ("feedback",)
SCAN_LIMIT = 1000  # newest ratings a summary looks at
SCORE_KEY = "user_rating"  # the feedback column in LangSmith

TraceScorer = Callable[[str, str, float, str], Awaitable[None]]  # run id, key, score, comment

# Reasons the assistant can act on by itself, for this user only. One fixed note id, so the
# newest opinion about length replaces the previous one instead of contradicting it.
_LENGTH_NOTE = "answer-length"
_LENGTH_PREFERENCE: dict[Reason, str] = {
    "too_long": "Prefers short, direct answers.",
    "too_short": "Prefers detailed answers with the full explanation.",
}


class FeedbackService:
    def __init__(
        self,
        store: BaseStore,
        *,
        dep: Dependency | None = None,
        memory: UserMemory | None = None,
        score_trace: TraceScorer | None = None,
    ) -> None:
        self.store = store
        self.dep = dep or Dependency("memory.store", MemoryStoreError)
        self.memory = memory
        self.score_trace = score_trace

    async def _call[T](self, fn: Callable[[], Awaitable[T]]) -> T:
        async def run() -> T:
            try:
                return await fn()
            except (AppError, TimeoutError):
                raise
            except Exception as exc:
                raise MemoryStoreError(f"feedback store failed: {type(exc).__name__}") from exc

        return await self.dep.call(run)

    async def rate(
        self,
        principal: Principal,
        answer: AnswerRecord,
        rating: Rating,
        reasons: Sequence[Reason] = (),
        comment: str = "",
    ) -> FeedbackRecord:
        """Store one rating. Rating the same answer again replaces the earlier rating."""
        key = f"{user_key(principal.user_id)}-{answer.answer_id}"
        previous = await self._call(lambda: self.store.aget(NAMESPACE, key))
        now = dt.datetime.now(dt.UTC).isoformat()
        text = mask_pii(normalize(comment)[0].strip())[0][:MAX_COMMENT_CHARS]
        record = FeedbackRecord(
            **answer.model_dump(),
            user_key=user_key(principal.user_id),
            role=principal.role.value,
            rating=rating,
            # Reasons explain a thumbs down; one left over from an earlier click means nothing.
            reasons=list(dict.fromkeys(reasons)) if rating == "down" else [],
            comment=text,
            prompt_version=PROMPT_VERSION,
            created_at=previous.value["created_at"] if previous else now,
            updated_at=now,
        )
        # index=False: ratings are counted, not searched by meaning, so no embedding call.
        await self._call(lambda: self.store.aput(NAMESPACE, key, record.model_dump(), index=False))
        log.info("feedback_received", rating=rating, reasons=record.reasons, intent=record.intent)
        await self._remember_length(principal, record)
        await self._score(record)
        return record

    async def _remember_length(self, principal: Principal, record: FeedbackRecord) -> None:
        if self.memory is None:
            return
        wanted = [_LENGTH_PREFERENCE[r] for r in record.reasons if r in _LENGTH_PREFERENCE]
        if len(wanted) != 1:  # nothing about length, or both at once
            return
        try:
            await self.memory.save(
                principal.user_id,
                "preference",
                wanted[0],
                memory_id=_LENGTH_NOTE,
                source="feedback",
            )
        except AppError as exc:  # the rating itself is stored; this is a bonus
            log.warning("feedback_preference_failed", code=exc.code)

    async def _score(self, record: FeedbackRecord) -> None:
        if self.score_trace is None:
            return
        note = "; ".join([*record.reasons, *([record.comment] if record.comment else [])])
        try:
            async with asyncio.timeout(5.0):
                await self.score_trace(
                    record.answer_id, SCORE_KEY, 1.0 if record.rating == "up" else 0.0, note
                )
        except Exception as exc:  # observability must not fail the user's request
            log.warning("trace_feedback_failed", error=type(exc).__name__)

    async def records(self, limit: int = SCAN_LIMIT) -> list[FeedbackRecord]:
        items = await self._call(lambda: self.store.asearch(NAMESPACE, limit=limit))
        found = [FeedbackRecord.model_validate(i.value) for i in items]
        return sorted(found, key=lambda r: r.updated_at, reverse=True)

    async def summary(self, recent: int = 10) -> FeedbackSummary:
        records = await self.records()
        down = [r for r in records if r.rating == "down"]
        total = len(records)
        return FeedbackSummary(
            total=total,
            up=total - len(down),
            down=len(down),
            satisfaction=round((total - len(down)) / total, 3) if total else None,
            reasons=dict(Counter(reason for r in down for reason in r.reasons).most_common()),
            documents=dict(Counter(d for r in down for d in r.doc_ids).most_common(10)),
            recent_down=down[:recent],
        )


def langsmith_scorer(client: Any, project: str) -> TraceScorer:
    """Write scores to LangSmith. The id is derived from the trace and the key, so a changed
    rating overwrites the first one instead of adding a second."""

    project_id: Any = None

    def send(run_id: str, key: str, value: float, comment: str) -> None:
        nonlocal project_id
        if project_id is None:  # LangSmith needs the project's id; it never changes
            project_id = client.read_project(project_name=project).id
        client.create_feedback(
            run_id=run_id,
            trace_id=run_id,
            session_id=project_id,
            key=key,
            score=value,
            comment=comment or None,
            feedback_id=uuid.uuid5(uuid.UUID(run_id), key),
        )

    async def score(run_id: str, key: str, value: float, comment: str) -> None:
        await asyncio.to_thread(send, run_id, key, value, comment)

    return score
