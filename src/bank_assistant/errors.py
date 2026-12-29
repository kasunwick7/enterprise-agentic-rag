"""Application exception hierarchy.

Two ideas drive this module:

1. **Classify failures, don't just raise them.** Each error class knows its HTTP status, a stable
   machine-readable ``code``, and whether it is ``retryable``. Retry logic, circuit breakers, the
   supervisor's degrade-or-reroute decisions and the API's error responses all read these
   attributes instead of string-matching messages.
2. **Two audiences, two messages.** ``detail`` is for logs and traces and may contain internals.
   ``user_message`` is what a bank employee sees. It never contains stack traces, hostnames,
   queries or other data.

API responses follow RFC 9457 (Problem Details for HTTP APIs); see :meth:`AppError.to_problem`.
"""

from __future__ import annotations

from typing import Any, ClassVar


class AppError(Exception):
    code: ClassVar[str] = "internal_error"
    http_status: ClassVar[int] = 500
    retryable: ClassVar[bool] = False
    default_user_message: ClassVar[str] = "Something went wrong on our side. Please try again."

    def __init__(
        self,
        detail: str = "",
        *,
        user_message: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.detail = detail or self.default_user_message
        self.user_message = user_message or self.default_user_message
        self.context: dict[str, Any] = context or {}
        super().__init__(self.detail)

    def to_problem(self, instance: str | None = None) -> dict[str, Any]:
        """RFC 9457 problem document. Only user-safe fields are included."""
        problem: dict[str, Any] = {
            "type": f"urn:problem:{self.code}",
            "title": self.code.replace("_", " ").capitalize(),
            "status": self.http_status,
            "detail": self.user_message,
            "code": self.code,
            "retryable": self.retryable,
        }
        if instance:
            problem["instance"] = instance
        return problem


# --- configuration -----------------------------------------------------------------------------


class ConfigurationError(AppError):
    """The service is misconfigured (missing key, unknown provider, missing package)."""

    code = "configuration_error"


# --- caller errors (4xx) -----------------------------------------------------------------------


class InvalidRequestError(AppError):
    code = "invalid_request"
    http_status = 422
    default_user_message = "The request was invalid."


class AuthenticationError(AppError):
    code = "unauthenticated"
    http_status = 401
    default_user_message = "Please sign in again."


class AuthorizationError(AppError):
    code = "forbidden"
    http_status = 403
    default_user_message = "You don't have permission to do that."


class NotFoundError(AppError):
    code = "not_found"
    http_status = 404
    default_user_message = "That item does not exist."


class ConflictError(AppError):
    code = "conflict"
    http_status = 409
    retryable = True
    default_user_message = "Another request is already working on this. Please wait for it."


class RateLimitExceededError(AppError):
    code = "rate_limited"
    http_status = 429
    retryable = True
    default_user_message = "You're sending requests too quickly. Please wait a moment."

    def __init__(self, retry_after_s: float, detail: str = "", **kwargs: Any) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(detail, **kwargs)

    def to_problem(self, instance: str | None = None) -> dict[str, Any]:
        return {**super().to_problem(instance), "retry_after_s": round(self.retry_after_s, 2)}


class GuardrailViolationError(AppError):
    """A guardrail blocked the request or response (prompt injection, unsafe tool use, ...)."""

    code = "guardrail_blocked"
    http_status = 400
    default_user_message = "I can't help with that request."


# --- dependency failures (5xx, usually retryable) ----------------------------------------------


class DependencyError(AppError):
    """An external service failed. Subclasses name which one, so callers can degrade precisely."""

    code = "dependency_unavailable"
    http_status = 503
    retryable = True
    default_user_message = "A service I depend on is temporarily unavailable. Please try again."


class LLMError(DependencyError):
    code = "llm_unavailable"


class LLMOutputError(LLMError):
    """The model answered, but not in the shape we asked for (even after repair attempts)."""

    code = "llm_invalid_output"
    http_status = 502


class VectorStoreError(DependencyError):
    code = "vector_store_unavailable"


class EmbeddingError(DependencyError):
    code = "embedding_unavailable"


class RerankerError(DependencyError):
    code = "reranker_unavailable"


class MCPError(DependencyError):
    code = "mcp_unavailable"


class MemoryStoreError(DependencyError):
    """The store behind long-term memory and feedback failed. A chat turn continues without it."""

    code = "memory_unavailable"
    default_user_message = "Saved notes and feedback are temporarily unavailable."


# --- tools -------------------------------------------------------------------------------------


class ToolError(AppError):
    code = "tool_failed"
    default_user_message = "A tool I tried to use failed."


class ToolTimeoutError(ToolError):
    code = "tool_timeout"
    http_status = 504
    retryable = True
    default_user_message = "A tool took too long to respond."


class SandboxUnavailableError(ToolError):
    """The sandbox itself is down or busy; the code never ran. Counts for its breaker."""

    code = "sandbox_unavailable"
    http_status = 503
    retryable = True


class ToolInputError(ToolError):
    """The agent called a tool with invalid parameters."""

    code = "tool_invalid_input"
    http_status = 422


# --- resilience (ADR 010) -----------------------------------------------------------------------


class CircuitOpenError(DependencyError):
    """Refused without calling: the dependency failed repeatedly and is paused.

    Not retryable: retrying at once would hit the same open circuit. Raised as a subclass of the
    caller's own error type (see ``resilience.guard.error_for``), so existing fallbacks such as
    ``except EmbeddingError`` keep working.
    """

    code = "circuit_open"
    retryable = False


class InjectedFaultError(DependencyError):
    """A fault injected on purpose (dev/test only) to rehearse an outage. Behaves like a real
    transient failure, so retries, breakers and fallbacks all react as they would in production."""

    code = "injected_fault"
