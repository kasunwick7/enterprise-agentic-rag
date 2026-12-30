from __future__ import annotations

from pathlib import Path

import pytest

from bank_assistant.knowledge.chunker import Chunker, estimate_tokens
from bank_assistant.knowledge.models import Catalog, CatalogEntry
from bank_assistant.knowledge.pdf_parser import PREAMBLE, ParsedDocument, ParsedSection, parse_pdf

CORPUS = Path(__file__).resolve().parents[3] / "data" / "corpus"


@pytest.fixture(scope="module")
def catalog() -> dict[str, CatalogEntry]:
    cat = Catalog.model_validate_json((CORPUS / "catalog.json").read_text())
    return {e.doc_id: e for e in cat.documents}


@pytest.fixture(scope="module")
def arc_pay() -> ParsedDocument:
    return parse_pdf((CORPUS / "architecture" / "ARC-PAY-001.pdf").read_bytes())


# --- parser --------------------------------------------------------------------------------------


def test_parser_recovers_title_and_nested_headings(arc_pay: ParsedDocument) -> None:
    assert arc_pay.title == "Payments Platform Architecture"
    paths = [s.heading_path for s in arc_pay.sections]
    assert paths[0] == (PREAMBLE,)  # document control table before the first heading
    assert ("Components", "Payment Gateway") in paths
    assert ("Known Risks",) in paths


def test_parser_strips_running_headers_and_footers(arc_pay: ParsedDocument) -> None:
    text = arc_pay.full_text()
    assert "HELIX COMMERCIAL BANK" not in text
    assert "Page 1" not in text


def test_parser_tracks_pages_and_rejoins_wrapped_lines(arc_pay: ParsedDocument) -> None:
    risks = next(s for s in arc_pay.sections if s.heading_path == ("Known Risks",))
    assert risks.page_start == 2
    # A bullet that wrapped across two visual lines comes back as one line.
    assert "salary-day peaks (INC-2025-0012, INC-2025-0071" in risks.text


def test_parser_keeps_bullets_and_table_rows(arc_pay: ParsedDocument) -> None:
    assert "Classification | CONFIDENTIAL" in arc_pay.sections[0].text
    principles = next(s for s in arc_pay.sections if s.heading_path == ("Design Principles",))
    assert principles.text.startswith("• Idempotency")


def test_every_corpus_pdf_parses_with_sections(catalog: dict[str, CatalogEntry]) -> None:
    for entry in catalog.values():
        parsed = parse_pdf((CORPUS / entry.file).read_bytes())
        assert parsed.title, entry.doc_id
        assert len(parsed.sections) >= 2, entry.doc_id


# --- chunker -------------------------------------------------------------------------------------


def _doc(*sections: tuple[tuple[str, ...], str]) -> ParsedDocument:
    return ParsedDocument(
        title="T",
        page_count=1,
        sections=[ParsedSection(path, text, 1, 1) for path, text in sections],
    )


def test_small_sections_are_packed_and_labelled(catalog: dict[str, CatalogEntry]) -> None:
    chunks = Chunker(max_tokens=200).chunk(
        catalog["INC-2026-0004"], _doc((("Summary",), "short summary"), (("Impact",), "few users"))
    )
    assert len(chunks) == 1
    assert chunks[0].section == "Summary; Impact"
    assert chunks[0].text.startswith("[INC-2026-0004] Salary Day Transfer Failures")


def test_large_section_is_split_with_overlap(catalog: dict[str, CatalogEntry]) -> None:
    sentences = " ".join(f"Sentence {i} about pool sizing and alerting." for i in range(60))
    chunks = Chunker(max_tokens=120, overlap_tokens=30).chunk(
        catalog["ARC-PAY-001"], _doc((("Design",), sentences))
    )
    assert len(chunks) > 3
    assert all(estimate_tokens(c.body) <= 130 for c in chunks)
    # Overlap: the end of one chunk reappears at the start of the next.
    assert chunks[0].body.split()[-1] in chunks[1].body


def test_chunk_ids_are_deterministic(catalog: dict[str, CatalogEntry]) -> None:
    doc = parse_pdf((CORPUS / catalog["ARC-PAY-001"].file).read_bytes())
    first = Chunker().chunk(catalog["ARC-PAY-001"], doc)
    second = Chunker().chunk(catalog["ARC-PAY-001"], doc)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert first[0].chunk_id == "ARC-PAY-001#000"


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValueError, match="overlap"):
        Chunker(max_tokens=100, overlap_tokens=100)
