"""Request context middleware: request id, access log, security headers, body-size limit.

Written as plain ASGI rather than Starlette's ``BaseHTTPMiddleware``: it wraps ``send``
instead of buffering the response, so streamed (SSE) responses pass through untouched.
"""

from __future__ import annotations

import json
import re
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from bank_assistant.logging_setup import bind_context, clear_context, get_logger

log = get_logger("bank_assistant.api.access")

_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",  # answers can contain internal information
}


class RequestContextMiddleware:
    def __init__(self, app: ASGIApp, max_body_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers") or [])
        incoming = headers.get(b"x-request-id", b"").decode("latin-1")
        # Accept a caller's id (useful across services) only if it is well-formed.
        request_id = incoming if _REQUEST_ID.match(incoming) else uuid.uuid4().hex[:16]
        scope.setdefault("state", {})["request_id"] = request_id
        status = 500
        started = time.perf_counter()

        async def send_with_headers(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                out = MutableHeaders(scope=message)
                out["X-Request-ID"] = request_id
                for name, value in SECURITY_HEADERS.items():
                    out.setdefault(name, value)
                # Set by the RateLimit dependency: the caller's remaining budget.
                decision = scope["state"].get("rate_limit")
                if decision is not None:
                    out["X-RateLimit-Limit"] = f"{decision.limit:g}"
                    out["X-RateLimit-Remaining"] = f"{int(decision.remaining)}"
            await send(message)

        bind_context(request_id=request_id)
        try:
            length = headers.get(b"content-length")
            if length is not None and length.isdigit() and int(length) > self.max_body_bytes:
                status = 413
                await _reject_too_large(send_with_headers, request_id)
                return
            await self.app(scope, receive, send_with_headers)
        finally:
            log.info(
                "http_request",
                method=scope.get("method"),
                path=scope.get("path"),
                status=status,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
            )
            clear_context()


async def _reject_too_large(send: Send, request_id: str) -> None:
    body = json.dumps(
        {
            "type": "urn:problem:payload_too_large",
            "title": "Payload too large",
            "status": 413,
            "detail": "The request body is too large.",
            "code": "payload_too_large",
            "retryable": False,
            "request_id": request_id,
        }
    ).encode()
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/problem+json"),
                (b"content-length", str(len(body)).encode()),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})
