"""Test doubles shared across the suite."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.messages.tool import tool_call_chunk as create_tool_call_chunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    """Returns scripted replies in order (an ``Exception`` entry is raised instead; an
    ``AIMessage`` entry is returned as is, which is how tests script tool calls).

    Records every message list it receives so tests can assert on prompts.
    """

    replies: list[Any] = Field(default_factory=list)  # str | AIMessage | Exception
    # Used once ``replies`` is empty: computes a reply from the prompt. For calls that run in
    # parallel (research batches), whose order is not fixed.
    respond: Any = None  # Callable[[list[BaseMessage]], str | AIMessage | Exception] | None
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _next_reply(self, messages: list[BaseMessage]) -> str | AIMessage:
        self.calls.append(list(messages))
        if self.replies:
            reply = self.replies.pop(0)
        elif self.respond is not None:
            reply = self.respond(list(messages))
        else:
            raise AssertionError("ScriptedChatModel ran out of replies")
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self._next_reply(messages)
        message = reply if isinstance(reply, AIMessage) else AIMessage(reply)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        """Word-by-word streaming, used when a caller (e.g. LangGraph) streams tokens."""
        reply = self._next_reply(messages)
        if isinstance(reply, AIMessage):  # tool calls arrive as one chunk
            chunks = [
                create_tool_call_chunk(
                    name=c["name"], args=json.dumps(c["args"]), id=c["id"], index=i
                )
                for i, c in enumerate(reply.tool_calls)
            ]
            yield ChatGenerationChunk(
                message=AIMessageChunk(content=reply.content, tool_call_chunks=chunks)
            )
            return
        for piece in re.findall(r"\S+\s*|\s+", reply):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> ScriptedChatModel:  # type: ignore[override]
        self.bound_tools.extend(tools)
        return self


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> AIMessage:
    """A scripted model reply that calls tools: ``tool_calls(("list_services", {}))``."""
    return AIMessage(
        "",
        tool_calls=[
            {"name": name, "args": args, "id": f"call-{i}", "type": "tool_call"}
            for i, (name, args) in enumerate(calls)
        ],
    )


class FakeSandbox:
    """Runs nothing: returns scripted output and records what it was given."""

    def __init__(self, stdout: str = "analysis output", ok: bool = True) -> None:
        self.stdout, self.ok = stdout, ok
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def run(self, code: str, data: dict[str, Any]) -> Any:
        from bank_assistant.tools.sandbox import SandboxResult, check_code

        check_code(code)
        self.calls.append((code, data))
        return SandboxResult(self.ok, self.stdout if self.ok else "", None if self.ok else "boom")
