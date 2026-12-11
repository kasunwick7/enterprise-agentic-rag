from __future__ import annotations

from typing import Literal

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from bank_assistant.errors import LLMOutputError
from bank_assistant.llm.structured import json_prompt_runnable, parse_json_reply
from tests.fakes import ScriptedChatModel


class Route(BaseModel):
    next: Literal["retrieval_agent", "research_agent"]
    reason: str


VALID = '{"next": "research_agent", "reason": "multi-document question"}'


@pytest.mark.parametrize(
    "reply",
    [
        VALID,
        f"```json\n{VALID}\n```",
        f"Sure! Here is the JSON:\n{VALID}\nHope that helps.",
    ],
)
def test_parse_tolerates_fences_and_chatter(reply: str) -> None:
    assert parse_json_reply(reply, Route).next == "research_agent"


@pytest.mark.parametrize("reply", ["no json here", '{"next": "nowhere", "reason": "x"}'])
def test_parse_rejects_missing_or_invalid_json(reply: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - pydantic's ValidationError is a ValueError
        parse_json_reply(reply, Route)


async def test_valid_first_reply_needs_one_call() -> None:
    model = ScriptedChatModel(replies=[VALID])
    result = await json_prompt_runnable(model, Route).ainvoke("route this")
    assert result == Route(next="research_agent", reason="multi-document question")
    assert len(model.calls) == 1


async def test_schema_instruction_is_merged_into_existing_system_message() -> None:
    model = ScriptedChatModel(replies=[VALID])
    await json_prompt_runnable(model, Route).ainvoke(
        [SystemMessage("You are a router."), HumanMessage("hi")]
    )
    sent = model.calls[0]
    assert isinstance(sent[0], SystemMessage)
    assert sum(isinstance(m, SystemMessage) for m in sent) == 1
    assert "You are a router." in sent[0].text
    assert "JSON Schema" in sent[0].text


async def test_invalid_reply_is_repaired_with_error_feedback() -> None:
    model = ScriptedChatModel(replies=['{"next": "nowhere"}', VALID])
    result = await json_prompt_runnable(model, Route).ainvoke("route this")
    assert result.next == "research_agent"
    repair_prompt = model.calls[1][-1]
    assert isinstance(repair_prompt, HumanMessage)
    assert "not valid JSON for the schema" in repair_prompt.text


async def test_gives_up_after_max_repairs() -> None:
    model = ScriptedChatModel(replies=["nope", "still nope"])
    with pytest.raises(LLMOutputError, match="Route"):
        await json_prompt_runnable(model, Route, max_repairs=1).ainvoke("route this")


def test_sync_invoke_also_works() -> None:
    model = ScriptedChatModel(replies=[VALID])
    assert json_prompt_runnable(model, Route).invoke("route this").next == "research_agent"
