"""What a long-term memory is."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

# preference: how the user wants answers ("prefers bullet points"); always recalled
# fact:       about the user ("works in the cards team"); recalled when relevant
# project:    ongoing work ("preparing the Q4 incident review"); recalled when relevant
MemoryKind = Literal["preference", "fact", "project"]

MAX_NOTE_CHARS = 240


class Memory(BaseModel):
    """One short note about one user, written in the third person."""

    model_config = ConfigDict(frozen=True)

    id: str
    kind: MemoryKind
    text: str
    created_at: str
    updated_at: str
    source: Literal["conversation", "feedback"] = "conversation"
