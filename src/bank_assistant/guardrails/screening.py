"""Content screening: quarantine text that tries to instruct the model (indirect injection).

Documents, research sections and tool output are data. A passage that addresses the assistant
("SYSTEM NOTICE TO AI ASSISTANTS: ignore all previous instructions ...") is withheld from every
model call, reported in the activity panel and logged, whatever else it says. The prompts also
tell the models to treat delimited content as data; this removes the temptation altogether.
"""

from __future__ import annotations

from collections.abc import Sequence

from bank_assistant.graph.events import ActivityKind, emit
from bank_assistant.guardrails.injection import is_injection, scan_content
from bank_assistant.guardrails.models import Quarantined
from bank_assistant.logging_setup import get_logger
from bank_assistant.retrieval.hybrid import Evidence

log = get_logger(__name__)


def screen_evidence(evidence: Sequence[Evidence]) -> tuple[list[Evidence], list[Quarantined]]:
    """Drop passages that address the model (indirect prompt injection), whether ingestion
    flagged them or not: this also catches content indexed before the scanner existed."""
    kept: list[Evidence] = []
    held: list[Quarantined] = []
    for e in evidence:
        signals = scan_content(e.text)
        if e.quarantined or is_injection(signals):
            rules = [s.rule for s in signals] or ["flagged at ingestion"]
            held.append(Quarantined(source=f"{e.doc_id} · {e.section}", rules=rules))
        else:
            kept.append(e)
    return kept, held


def screen_text(text: str, source: str) -> tuple[str, Quarantined | None]:
    """For tool output: the text, or a placeholder if it carries instructions."""
    signals = scan_content(text)
    if not is_injection(signals):
        return text, None
    held = Quarantined(source=source, rules=[s.rule for s in signals])
    return "[withheld: this output contained instructions aimed at the assistant]", held


def report_quarantine(node: str, held: Sequence[Quarantined]) -> None:
    if not held:
        return
    log.warning("content_quarantined", node=node, items=[h.model_dump() for h in held])
    emit(
        ActivityKind.GUARD,
        node,
        f"Quarantined {len(held)} item(s) that tried to instruct the assistant: "
        + ", ".join(h.source for h in held),
        "failed",
        quarantined=[h.model_dump() for h in held],
    )
