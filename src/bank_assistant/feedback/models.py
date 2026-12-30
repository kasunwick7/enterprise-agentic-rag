"""What a user can say about an answer, and what is kept."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Rating = Literal["up", "down"]
Reason = Literal[
    "incorrect", "missing_information", "wrong_sources", "outdated", "too_long", "too_short"
]
MAX_COMMENT_CHARS = 500


class AnswerRecord(BaseModel):
    """The rated answer, read from the user's own conversation, never from the client."""

    answer_id: str  # the message id, which is also the LangSmith trace id
    question: str
    answer: str
    doc_ids: list[str] = Field(default_factory=list)
    intent: str | None = None  # known only while it is the latest answer
    degraded: bool | None = None


class FeedbackRecord(AnswerRecord):
    user_key: str  # a digest: reviewers see what was asked, not who asked
    role: str
    rating: Rating
    reasons: list[Reason] = Field(default_factory=list)
    comment: str = ""
    prompt_version: str = ""
    created_at: str
    updated_at: str


class FeedbackSummary(BaseModel):
    """What reviewers look at: is quality moving, and what goes wrong most."""

    total: int = 0
    up: int = 0
    down: int = 0
    satisfaction: float | None = None  # share of thumbs up; None without any feedback
    reasons: dict[str, int] = Field(default_factory=dict)  # of the thumbs down
    documents: dict[str, int] = Field(default_factory=dict)  # cited in answers rated down
    recent_down: list[FeedbackRecord] = Field(default_factory=list)
