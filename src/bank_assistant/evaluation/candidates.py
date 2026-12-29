"""Turn badly rated answers into draft evaluation cases.

The draft holds what the user asked, what they got and why they disliked it. It is not a case
yet: a person decides whether the user was right, writes the reference answer and moves it to
``evals/answer_cases.yaml``. The export contains real questions, so it is git-ignored.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import yaml

from bank_assistant.evaluation.answer_eval import AnswerCase
from bank_assistant.feedback.models import FeedbackRecord

HEADER = """\
# Draft cases from answers rated down. For each: is the user right? If so, write `reference` and
# `expect`, delete `review`, and move the case to answer_cases.yaml. This file is git-ignored:
# remove anything personal before a question leaves it.
"""


def _slug(text: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:6]) or "case"


def draft_cases(
    records: Sequence[FeedbackRecord], known: Sequence[AnswerCase] = ()
) -> list[dict[str, Any]]:
    """One draft per question that was rated down and is not in the suite yet."""
    seen = {t.ask.strip().lower() for c in known for t in c.turns}
    drafts: list[dict[str, Any]] = []
    for r in records:
        question = r.question.strip()
        if r.rating != "down" or not question or question.lower() in seen:
            continue
        seen.add(question.lower())
        drafts.append(
            {
                "id": f"fb-{_slug(question)}",
                "tags": ["feedback"],
                "role": r.role,
                "ask": question,
                "expect": {"cites": r.doc_ids},
                "reference": "TODO",
                "review": {
                    "reasons": list(r.reasons),
                    "comment": r.comment,
                    "answer": r.answer,
                    "degraded": r.degraded,
                    "trace": r.answer_id,
                },
            }
        )
    return drafts


def render_drafts(drafts: Sequence[dict[str, Any]]) -> str:
    return HEADER + yaml.safe_dump(list(drafts), sort_keys=False, allow_unicode=True, width=96)
