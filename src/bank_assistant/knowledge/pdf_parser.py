"""Layout-aware PDF parsing: recover headings and sections from font metrics.

A PDF does not store "headings" or "paragraphs". It stores runs of glyphs at x/y positions in
some font and size. To chunk by section we have to *reconstruct* structure:

1. **Drop running headers and footers.** They repeat on every page ("HELIX COMMERCIAL BANK",
   "Page 3") and would pollute every chunk. We drop lines inside the top/bottom margin bands.
2. **Find the body font size**: the size carrying the most characters.
3. **Headings** are bold lines noticeably larger than the body. Distinct heading sizes map to
   levels: the largest on page 1 is the document title, then H1, H2, ...
4. **Measure the text spans, not the glyph decorations.** Bullet glyphs are drawn in a symbol
   font at a larger size and often extract as U+FFFD. Using the largest span on a line would
   misclassify every bullet as a heading.

Output is a list of sections, each with its heading path and page range. The page range gives
precise citations ("ARC-PAY-001, p.2").

Alternative: ``pymupdf4llm`` converts PDFs to Markdown with similar heuristics. We do it by
hand here so each decision is visible and testable.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import pymupdf

_MARGIN_BAND = 0.06  # fraction of page height treated as header/footer zone
_HEADING_RATIO = 1.15  # heading must be at least 15% larger than body text
_BOLD_FLAG = 16  # PyMuPDF span flag bit for bold
_BULLET_GLYPHS = {"�", "•", "▪", "◦", "●", "-"}
_HEADING_NUMBER = re.compile(r"^\d+(\.\d+)*\.?\s+")
PREAMBLE = "Preamble"


@dataclass(frozen=True)
class _Block:
    """One visual block (usually a paragraph, list item, heading or table row)."""

    text: str
    size: float  # character-weighted font size of the real text spans
    bold: bool
    page: int  # 1-based


@dataclass
class ParsedSection:
    heading_path: tuple[str, ...]
    text: str
    page_start: int
    page_end: int


@dataclass
class ParsedDocument:
    title: str
    page_count: int
    sections: list[ParsedSection] = field(default_factory=list)

    def full_text(self) -> str:
        return "\n\n".join(s.text for s in self.sections)


def parse_pdf(data: bytes) -> ParsedDocument:
    with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call]
        page_count = doc.page_count
        blocks = list(_extract_blocks(doc))
    if not blocks:
        return ParsedDocument(title="", page_count=page_count)

    body_size = _dominant_size(blocks)
    heading_sizes = sorted(
        {round(b.size, 1) for b in blocks if b.bold and b.size >= body_size * _HEADING_RATIO},
        reverse=True,
    )
    title_size = heading_sizes[0] if heading_sizes else None
    level_of = {size: level for level, size in enumerate(heading_sizes)}  # title=0, H1=1, ...

    title = ""
    path: list[str] = []
    sections: list[ParsedSection] = []
    current: ParsedSection | None = None

    for block in blocks:
        size = round(block.size, 1)
        is_heading = block.bold and size in level_of
        if is_heading and size == title_size and block.page == 1 and not title:
            title = block.text
            continue
        if is_heading:
            level = level_of[size]
            path = [*path[: level - 1], _strip_numbering(block.text)]
            current = None  # next body block opens a new section under this heading
            continue
        if current is None:
            current = ParsedSection(
                heading_path=tuple(path) or (PREAMBLE,),
                text=block.text,
                page_start=block.page,
                page_end=block.page,
            )
            sections.append(current)
        else:
            current.text += "\n" + block.text
            current.page_end = block.page

    return ParsedDocument(title=title, page_count=page_count, sections=sections)


# --- helpers -------------------------------------------------------------------------------------


def _extract_blocks(doc: Any) -> Iterator[_Block]:  # pymupdf.Document is only partly typed
    for page_index, page in enumerate(doc):
        height = page.rect.height
        top, bottom = height * _MARGIN_BAND, height * (1 - _MARGIN_BAND)
        page_dict = page.get_text("dict", sort=True)
        for block in page_dict["blocks"]:
            if block["type"] != 0:  # 0 = text, 1 = image
                continue
            rows: dict[float, list[str]] = {}
            sizes: Counter[float] = Counter()
            bold_chars = total_chars = 0
            for line in block["lines"]:
                y0, y1 = line["bbox"][1], line["bbox"][3]
                if y1 < top or y0 > bottom:
                    continue  # running header / footer
                parts: list[str] = []
                for span in line["spans"]:
                    text = span["text"]
                    if text.strip() in _BULLET_GLYPHS and len(text.strip()) == 1:
                        parts.append("•")
                        continue  # decoration: don't let its font size count
                    if not text.strip():
                        continue
                    parts.append(text.strip())
                    n = len(text.strip())
                    sizes[round(span["size"], 1)] += n
                    total_chars += n
                    if span["flags"] & _BOLD_FLAG or "Bold" in span["font"]:
                        bold_chars += n
                if parts:
                    # Lines sharing a baseline are cells of one table row.
                    rows.setdefault(round(y0, 0), []).append(" ".join(parts))
            if not rows or total_chars == 0:
                continue
            row_texts = [" | ".join(cells) for _, cells in sorted(rows.items())]
            yield _Block(
                text=_join_wrapped(row_texts),
                size=sizes.most_common(1)[0][0],
                bold=bold_chars > total_chars / 2,
                page=page_index + 1,
            )


def _join_wrapped(lines: list[str]) -> str:
    """Re-join visual lines that the layout engine wrapped, fixing hyphenation at line ends."""
    text = ""
    for line in lines:
        if not text:
            text = line
        elif text.endswith("-") and not text.endswith(" -"):
            text = text[:-1] + line  # word hyphenated across lines
        else:
            text += " " + line
    return text


def _dominant_size(blocks: list[_Block]) -> float:
    weights: Counter[float] = Counter()
    for b in blocks:
        weights[round(b.size, 1)] += len(b.text)
    return weights.most_common(1)[0][0]


def _strip_numbering(heading: str) -> str:
    return _HEADING_NUMBER.sub("", heading).strip()
