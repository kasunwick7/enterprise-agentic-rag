"""HTTP client the Streamlit app uses to talk to the API.

The UI never imports the graph or the retriever: it is a pure API client, exactly like any
other front end would be. That keeps the UI replaceable and the API the only entry point
(authentication, rate limits and audit logs all live there).
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
from httpx_sse import connect_sse


class ApiError(Exception):
    """A problem response (RFC 9457) or a transport failure, ready to show to the user."""

    def __init__(self, status: int, code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.retryable = retryable

    @classmethod
    def from_response(cls, response: httpx.Response) -> ApiError:
        try:
            problem = response.json()
        except ValueError:
            problem = {}
        return cls(
            status=response.status_code,
            code=str(problem.get("code", "http_error")),
            message=str(problem.get("detail") or response.reason_phrase or "Request failed"),
            retryable=bool(problem.get("retryable", response.status_code >= 500)),
        )


class ApiClient:
    def __init__(
        self, base_url: str, timeout_s: float = 300.0, transport: httpx.BaseTransport | None = None
    ) -> None:
        # Long read timeout: an answer can take a while, and the server sends keep-alive
        # comments every 15 s, so a silent connection for this long really is dead.
        timeout = httpx.Timeout(connect=5.0, read=timeout_s, write=10.0, pool=5.0)
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def _request(
        self, method: str, path: str, token: str | None = None, **kw: Any
    ) -> httpx.Response:
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            response = self._http.request(method, path, headers=headers, **kw)
        except httpx.HTTPError as exc:
            raise ApiError(
                0, "api_unreachable", "The assistant service is unreachable.", True
            ) from exc
        if response.is_error:
            raise ApiError.from_response(response)
        return response

    def health(self) -> dict[str, Any]:
        try:
            response = self._http.get("/health/ready")
        except httpx.HTTPError:
            return {"status": "unreachable", "checks": {}}
        body: dict[str, Any] = response.json()
        return body

    def me(self, token: str) -> dict[str, Any]:
        body: dict[str, Any] = self._request("GET", "/v1/me", token).json()
        return body

    def thread(self, token: str, thread_id: str) -> dict[str, Any]:
        """``{"messages": [...], "pending_action": {...} | None}``."""
        body: dict[str, Any] = self._request(
            "GET", f"/v1/threads/{thread_id}/messages", token
        ).json()
        return body

    def history(self, token: str, thread_id: str) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = self.thread(token, thread_id)["messages"]
        return messages

    # --- operations (admins: resilience drills, ADR 010) --------------------------------------

    def resilience(self, token: str) -> dict[str, Any]:
        body: dict[str, Any] = self._request("GET", "/v1/ops/resilience", token).json()
        return body

    def set_faults(self, token: str, faults: str) -> dict[str, Any]:
        body: dict[str, Any] = self._request(
            "PUT", "/v1/ops/faults", token, json={"faults": faults}
        ).json()
        return body

    def clear_faults(self, token: str) -> dict[str, Any]:
        body: dict[str, Any] = self._request("DELETE", "/v1/ops/faults", token).json()
        return body

    def reset_breakers(self, token: str) -> dict[str, Any]:
        body: dict[str, Any] = self._request("POST", "/v1/ops/breakers/reset", token).json()
        return body

    # --- feedback and saved notes --------------------------------------------------------------

    def rate(
        self,
        token: str,
        thread_id: str,
        answer_id: str,
        rating: str,
        reasons: list[str] | None = None,
        comment: str = "",
    ) -> None:
        payload = {
            "thread_id": thread_id,
            "answer_id": answer_id,
            "rating": rating,
            "reasons": reasons or [],
            "comment": comment,
        }
        self._request("POST", "/v1/feedback", token, json=payload)

    def feedback_summary(self, token: str) -> dict[str, Any]:
        body: dict[str, Any] = self._request("GET", "/v1/ops/feedback", token).json()
        return body

    def memories(self, token: str) -> dict[str, Any]:
        """``{"enabled": bool, "memories": [...]}``."""
        body: dict[str, Any] = self._request("GET", "/v1/memories", token).json()
        return body

    def forget(self, token: str, memory_id: str | None = None) -> None:
        """Forget one note, or everything when no id is given."""
        path = f"/v1/memories/{memory_id}" if memory_id else "/v1/memories"
        self._request("DELETE", path, token)

    def delete_thread(self, token: str, thread_id: str) -> None:
        self._request("DELETE", f"/v1/threads/{thread_id}", token)

    def stream_chat(self, token: str, thread_id: str, message: str) -> Iterator[dict[str, Any]]:
        """Yield the turn's events as dicts (``{"event": "token", "text": ...}``, ...)."""
        payload = {"message": message, "thread_id": thread_id}
        yield from self._stream(token, "/v1/chat/stream", payload)

    def stream_decision(
        self, token: str, thread_id: str, approved: bool, comment: str = ""
    ) -> Iterator[dict[str, Any]]:
        """Approve or reject the pending action; yields the rest of the paused turn."""
        payload = {"approved": approved, "comment": comment}
        yield from self._stream(token, f"/v1/threads/{thread_id}/approval", payload)

    def _stream(self, token: str, path: str, payload: dict[str, Any]) -> Iterator[dict[str, Any]]:
        headers = {"Authorization": f"Bearer {token}"}
        try:
            with connect_sse(self._http, "POST", path, json=payload, headers=headers) as source:
                if source.response.is_error:
                    source.response.read()
                    raise ApiError.from_response(source.response)
                for sse in source.iter_sse():
                    if not sse.data:
                        # A keep-alive comment (sent when a step is silent for 15 s). It has no
                        # data, but httpx-sse reports it as an event once ids are in use.
                        continue
                    yield {"event": sse.event, **sse.json()}
        except httpx.HTTPError as exc:
            raise ApiError(0, "api_unreachable", "Lost connection to the assistant.", True) from exc
