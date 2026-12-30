"""Render the mock knowledge base from YAML sources into PDFs plus a catalog.

    uv run python tools/generate_corpus.py

Inputs : data/corpus_src/*.yaml   (human-editable content)
Outputs: data/corpus/<type>/<doc_id>.pdf
         data/corpus/catalog.json (authoritative metadata + sha256 of each PDF)

This is a dev tool, not part of the runtime package: in a real bank the PDFs and the catalog
would come from the document management system. Ingestion only ever reads the outputs.

Output is deterministic (reportlab "invariant" mode removes timestamps and random ids), so
regenerating unchanged sources produces byte-identical PDFs and the same hashes. That keeps git
diffs clean and lets ingestion skip unchanged documents.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import yaml
from pydantic import BaseModel, ConfigDict
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    ListFlowable,
    ListItem,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from bank_assistant.knowledge.models import Catalog, CatalogEntry, DocumentMetadata

rl_config.invariant = 1  # deterministic PDFs

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "corpus_src"
OUTPUT_DIR = ROOT / "data" / "corpus"
BANK = "HELIX COMMERCIAL BANK"


class SourceSection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    heading: str
    paragraphs: list[str] = []
    bullets: list[str] = []
    subsections: list[SourceSection] = []


class SourceDocument(DocumentMetadata):
    sections: list[SourceSection]


# --- styles --------------------------------------------------------------------------------------
# Distinct font sizes per heading level matter: the PDF parser recovers document structure from
# font size alone, because a PDF stores positioned text runs, not "headings".
TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=20, leading=24, spaceAfter=10)
H1 = ParagraphStyle(
    "h1", fontName="Helvetica-Bold", fontSize=15, leading=19, spaceBefore=12, spaceAfter=6
)
H2 = ParagraphStyle(
    "h2", fontName="Helvetica-Bold", fontSize=12.5, leading=16, spaceBefore=8, spaceAfter=4
)
BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=10, leading=14, spaceAfter=6)
CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=9, leading=11)


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    # reportlab paragraphs use an XML-like markup, so source text must be escaped.
    return Paragraph(escape(text), style)


def _section_flowables(section: SourceSection, number: str, level: int) -> list[Any]:
    flow: list[Any] = [_p(f"{number} {section.heading}", H1 if level == 1 else H2)]
    flow += [_p(text, BODY) for text in section.paragraphs]
    if section.bullets:
        items = [ListItem(_p(b, BODY), leftIndent=12) for b in section.bullets]
        flow.append(ListFlowable(items, bulletType="bullet", start="•", leftIndent=12))
    for i, sub in enumerate(section.subsections, start=1):
        flow += _section_flowables(sub, f"{number}{i}.", level + 1)
    return flow


def _control_table(doc: SourceDocument) -> Table:
    rows = [
        ("Document ID", doc.doc_id),
        ("Department", doc.department.value.replace("_", " ").title()),
        ("Document type", doc.document_type.value.replace("_", " ").title()),
        ("Classification", doc.access_level.value.upper()),
        ("Owner", doc.owner),
        ("Date", doc.created_date.isoformat()),
    ]
    table = Table([[_p(k, CELL), _p(v, CELL)] for k, v in rows], colWidths=[40 * mm, 120 * mm])
    table.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("BACKGROUND", (0, 0), (0, -1), colors.whitesmoke),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def _page_decorator(doc: SourceDocument) -> Any:
    def draw(canvas: Canvas, template: SimpleDocTemplate) -> None:
        width, height = A4
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(18 * mm, height - 12 * mm, BANK)
        canvas.drawRightString(width - 18 * mm, height - 12 * mm, doc.access_level.value.upper())
        canvas.drawString(18 * mm, 10 * mm, doc.doc_id)
        canvas.drawRightString(width - 18 * mm, 10 * mm, f"Page {template.page}")
        canvas.restoreState()

    return draw


def render_pdf(doc: SourceDocument, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    template = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=22 * mm,
        bottomMargin=20 * mm,
        title=doc.title,
        author=doc.owner,
        subject=f"{doc.document_type.value} - {doc.department.value}",
        creator="Helix document generator",
    )
    story: list[Any] = [_p(doc.title, TITLE), _control_table(doc), Spacer(1, 6 * mm)]
    for i, section in enumerate(doc.sections, start=1):
        story += _section_flowables(section, f"{i}.", level=1)
    decorate = _page_decorator(doc)
    template.build(story, onFirstPage=decorate, onLaterPages=decorate)


def load_sources() -> list[SourceDocument]:
    docs: list[SourceDocument] = []
    for source in sorted(SOURCE_DIR.glob("*.yaml")):
        for raw in yaml.safe_load(source.read_text(encoding="utf-8")):
            docs.append(SourceDocument.model_validate(raw))
    return docs


def main() -> None:
    entries: list[CatalogEntry] = []
    for doc in load_sources():
        relative = Path(doc.document_type.value) / f"{doc.doc_id}.pdf"
        pdf_path = OUTPUT_DIR / relative
        render_pdf(doc, pdf_path)
        sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        metadata = doc.model_dump(exclude={"sections"})
        entries.append(CatalogEntry(**metadata, file=relative.as_posix(), sha256=sha256))

    catalog = Catalog(documents=sorted(entries, key=lambda e: e.doc_id))  # validates uniqueness
    (OUTPUT_DIR / "catalog.json").write_text(
        json.dumps(catalog.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    print(f"Rendered {len(entries)} PDFs and catalog.json into {OUTPUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
