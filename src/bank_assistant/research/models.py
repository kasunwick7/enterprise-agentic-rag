"""Research data: sections in the working set, findings, the report. All of these live in
graph state and checkpoints, so they are registered in ``graph.state.STATE_TYPES``."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from bank_assistant.knowledge.models import AccessLevel


class Section(BaseModel):
    """One whole document section in the research working set."""

    model_config = ConfigDict(frozen=True)

    id: str  # "S1", "S2", ... stable within one research run
    doc_id: str
    title: str
    heading: str  # "Root Cause" or "Design > Failure Modes"
    document_type: str
    department: str
    access_level: AccessLevel
    created_date: str
    page_start: int
    page_end: int
    text: str

    @property
    def size(self) -> int:
        return len(self.text)


class Finding(BaseModel):
    claim: str
    evidence: list[str] = Field(default_factory=list)  # section ids that support the claim


class ResearchReport(BaseModel):
    question: str
    summary: str = ""
    findings: list[Finding] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)  # facts computed by the exploration code
    sections: list[Section] = Field(default_factory=list)  # every section a finding cites
    code: str = ""  # the exploration program, for the activity panel and traces
    depth_reached: int = 0
    llm_calls: int = 0
    degraded: list[str] = Field(default_factory=list)  # what went wrong, if anything
