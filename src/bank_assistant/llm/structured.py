"""Getting typed (Pydantic) objects out of chat models.

Agents need machine-readable decisions ("route to research_agent", "this input is an injection
attempt"), not prose. There are two ways to get them:

``native``
    Use the provider's own mechanism (tool calling / JSON-schema mode) via LangChain's
    ``with_structured_output``. Most reliable when the model supports it well.

``json_prompt``
    For models whose native support is missing or flaky (e.g. Gemma through the Gemini API):
    put the JSON Schema in the system prompt, parse the reply, validate it with Pydantic, and on
    failure send the validation error back and ask the model to fix it. This is the
    *validate-and-repair* loop. It costs tokens, but works with almost any instruction-following
    model.
"""

from __future__ import annotations

import json
import re
from typing import cast

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    convert_to_messages,
)
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from bank_assistant.config import StructuredOutputMethod
from bank_assistant.errors import LLMOutputError

_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_MAX_ERROR_CHARS = 800


def structured_runnable[T: BaseModel](
    model: BaseChatModel,
    method: StructuredOutputMethod,
    schema: type[T],
    *,
    max_repairs: int = 1,
) -> Runnable[LanguageModelInput, T]:
    """Wrap ``model`` so that invoking it returns an instance of ``schema``."""
    if method is StructuredOutputMethod.NATIVE:
        return cast(Runnable[LanguageModelInput, T], model.with_structured_output(schema))
    return json_prompt_runnable(model, schema, max_repairs=max_repairs)


# --- json_prompt strategy ----------------------------------------------------------------------


def schema_instruction(schema: type[BaseModel]) -> str:
    json_schema = json.dumps(schema.model_json_schema(), indent=None, separators=(",", ":"))
    return (
        "Respond with ONLY a single JSON object that validates against this JSON Schema. "
        "Do not add explanations, markdown or code fences.\n"
        f"JSON Schema: {json_schema}"
    )


def parse_json_reply[T: BaseModel](text: str, schema: type[T]) -> T:
    """Extract the JSON object from a model reply and validate it.

    Models often wrap JSON in code fences or add a sentence before it, despite instructions, so
    we look for a fenced block first, then fall back to the outermost ``{ ... }`` span.

    Raises ``ValueError`` (pydantic's ``ValidationError`` is a subclass) when no valid object
    can be found.
    """
    fenced = _CODE_FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    start, end = candidate.find("{"), candidate.rfind("}")
    if start == -1 or end < start:
        raise ValueError("reply contains no JSON object")
    return schema.model_validate_json(candidate[start : end + 1])


def _to_messages(value: LanguageModelInput) -> list[BaseMessage]:
    if isinstance(value, PromptValue):
        return value.to_messages()
    if isinstance(value, str):
        return [HumanMessage(value)]
    return convert_to_messages(value)


def _with_instruction(messages: list[BaseMessage], instruction: str) -> list[BaseMessage]:
    """Merge the schema instruction into the leading system message (or add one).

    Some providers reject more than one system message, so we merge rather than append.
    """
    if messages and isinstance(messages[0], SystemMessage) and isinstance(messages[0].content, str):
        merged = SystemMessage(f"{messages[0].content}\n\n{instruction}")
        return [merged, *messages[1:]]
    return [SystemMessage(instruction), *messages]


def _repair_message(error: Exception) -> HumanMessage:
    detail = str(error)[:_MAX_ERROR_CHARS]
    return HumanMessage(
        "Your previous reply could not be used because it was not valid JSON for the schema.\n"
        f"Error: {detail}\n"
        "Reply again with ONLY the corrected JSON object."
    )


def json_prompt_runnable[T: BaseModel](
    model: BaseChatModel, schema: type[T], *, max_repairs: int = 1
) -> Runnable[LanguageModelInput, T]:
    instruction = schema_instruction(schema)

    def _fail(last_error: Exception | None) -> LLMOutputError:
        return LLMOutputError(
            f"model did not return valid {schema.__name__} after {max_repairs + 1} attempts: "
            f"{last_error}",
            context={"schema": schema.__name__},
        )

    async def _ainvoke(value: LanguageModelInput) -> T:
        messages = _with_instruction(_to_messages(value), instruction)
        last_error: Exception | None = None
        for _ in range(max_repairs + 1):
            reply = await model.ainvoke(messages)
            try:
                return parse_json_reply(reply.text, schema)
            except ValueError as exc:
                last_error = exc
                messages = [*messages, reply, _repair_message(exc)]
        raise _fail(last_error)

    def _invoke(value: LanguageModelInput) -> T:
        messages = _with_instruction(_to_messages(value), instruction)
        last_error: Exception | None = None
        for _ in range(max_repairs + 1):
            reply = model.invoke(messages)
            try:
                return parse_json_reply(reply.text, schema)
            except ValueError as exc:
                last_error = exc
                messages = [*messages, reply, _repair_message(exc)]
        raise _fail(last_error)

    return RunnableLambda(_invoke, afunc=_ainvoke, name=f"json_prompt[{schema.__name__}]")
