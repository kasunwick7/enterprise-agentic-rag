"""Smoke tests against the real configured providers. Run with: uv run pytest -m integration"""

from __future__ import annotations

from typing import Literal

import pytest
from pydantic import BaseModel

from bank_assistant.config import ModelSlot, Settings
from bank_assistant.llm import LLMFactory

pytestmark = pytest.mark.integration


class Intent(BaseModel):
    intent: Literal["question", "greeting", "other"]


@pytest.fixture(scope="module")
def factory() -> LLMFactory:
    settings = Settings()  # reads the real .env
    if settings.google_api_key is None:
        pytest.skip("GOOGLE_API_KEY not configured")
    return LLMFactory(settings)


@pytest.mark.parametrize("slot", [ModelSlot.ROUTER, ModelSlot.SYNTHESIZER])
async def test_slot_returns_structured_output(factory: LLMFactory, slot: ModelSlot) -> None:
    result = (
        await factory.for_slot(slot)
        .structured(Intent)
        .ainvoke("Classify the intent of this message: 'What is our card dispute policy?'")
    )
    assert result.intent == "question"


async def test_synthesizer_streams_tokens(factory: LLMFactory) -> None:
    chunks = [
        c async for c in factory.for_slot(ModelSlot.SYNTHESIZER).chat().astream("Say 'ready'.")
    ]
    assert len(chunks) >= 1
    assert "ready" in "".join(c.text for c in chunks).lower()
