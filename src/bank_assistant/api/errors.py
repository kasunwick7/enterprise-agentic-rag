"""Every error leaves the API as an RFC 9457 problem document (``application/problem+json``).

One shape for every failure means clients need one error path. Only user-safe text is sent;
internal details go to the logs, correlated by ``request_id``.
"""

from __future__ import annotations

import math
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from bank_assistant.errors import AppError, AuthenticationError, RateLimitExceededError
from bank_assistant.logging_setup import get_logger

log = get_logger(__name__)
PROBLEM_JSON = "application/problem+json"


def problem_response(
    status: int, problem: dict[str, Any], request: Request, headers: dict[str, str] | None = None
) -> JSONResponse:
    problem = {**problem, "instance": request.url.path}
    if request_id := getattr(request.state, "request_id", None):
        problem["request_id"] = request_id
    return JSONResponse(problem, status_code=status, media_type=PROBLEM_JSON, headers=headers)


async def _app_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)  # noqa: S101 - registered for AppError only
    headers: dict[str, str] = {}
    if isinstance(exc, RateLimitExceededError):
        # Round *up*: a client that retries exactly on time must find a token waiting.
        headers["Retry-After"] = str(max(1, math.ceil(exc.retry_after_s)))
    if isinstance(exc, AuthenticationError):
        headers["WWW-Authenticate"] = 'Bearer realm="bank-assistant"'
    level = log.warning if exc.http_status < 500 else log.error
    level("request_failed", code=exc.code, status=exc.http_status, error=exc.detail)
    return problem_response(exc.http_status, exc.to_problem(), request, headers)


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)  # noqa: S101
    # Field locations and messages only: never echo the submitted input back.
    errors = [
        {"loc": ".".join(str(p) for p in e.get("loc", ())), "msg": e.get("msg", "")}
        for e in exc.errors()
    ]
    problem = {
        "type": "urn:problem:invalid_request",
        "title": "Invalid request",
        "status": 422,
        "detail": "The request was invalid.",
        "code": "invalid_request",
        "retryable": False,
        "errors": errors,
    }
    return problem_response(422, problem, request)


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, StarletteHTTPException)  # noqa: S101
    code = {404: "not_found", 405: "method_not_allowed", 413: "payload_too_large"}.get(
        exc.status_code, "http_error"
    )
    problem = {
        "type": f"urn:problem:{code}",
        "title": code.replace("_", " ").capitalize(),
        "status": exc.status_code,
        "detail": str(exc.detail),
        "code": code,
        "retryable": False,
    }
    return problem_response(exc.status_code, problem, request)


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled_error", path=request.url.path)
    problem = {
        "type": "urn:problem:internal_error",
        "title": "Internal error",
        "status": 500,
        "detail": "Something went wrong on our side. Please try again.",
        "code": "internal_error",
        "retryable": True,
    }
    return problem_response(500, problem, request)


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(AppError, _app_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _unhandled)
