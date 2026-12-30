from __future__ import annotations

from bank_assistant.errors import (
    AppError,
    DependencyError,
    LLMOutputError,
    RateLimitExceededError,
    VectorStoreError,
)


def test_problem_document_hides_internal_detail() -> None:
    err = VectorStoreError("pinecone 503 at host idx-abc.svc.pinecone.io")
    problem = err.to_problem(instance="/v1/chat")
    assert problem["status"] == 503
    assert problem["code"] == "vector_store_unavailable"
    assert problem["retryable"] is True
    assert "pinecone.io" not in str(problem)  # internals stay in logs only
    assert err.detail.startswith("pinecone 503")


def test_classification_lets_callers_degrade_by_type() -> None:
    assert isinstance(VectorStoreError(), DependencyError)
    assert isinstance(LLMOutputError(), DependencyError)
    assert LLMOutputError.http_status == 502


def test_rate_limit_carries_retry_after() -> None:
    problem = RateLimitExceededError(retry_after_s=1.234).to_problem()
    assert problem["status"] == 429
    assert problem["retry_after_s"] == 1.23


def test_custom_user_message_overrides_default() -> None:
    assert AppError("boom", user_message="Try later").to_problem()["detail"] == "Try later"
