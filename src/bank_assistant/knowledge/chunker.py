"""Structure-aware chunking.

Chunking decides what a "search hit" is, and that drives retrieval quality more than most
other choices:

- **Respect structure.** Chunks follow section boundaries from the parser, so one chunk rarely
  mixes "Root Cause" with "Action Items".
- **Pack small sections.** Incident reports have many short sections (Summary, Impact, ...). A
  20-token chunk carries too little meaning to embed well, so consecutive small sections are
  packed together up to ``max_tokens``.
- **Split large sections** recursively (paragraph → line → sentence → word) with overlap, so a
  sentence cut at a boundary still appears whole in one of the two chunks.
- **Contextual header.** Every chunk starts with ``[doc_id] title (type)`` and its section path.
  A chunk that says only "the pool was raised to 80" is ambiguous; with the header, both the
  embedding and BM25 know it is about INC-2025-0012 and the payment gateway. It also makes
  document ids keyword-searchable on every chunk.
- **Deterministic ids** ``<doc_id>#<nnn>``: re-ingesting the same document overwrites the same
  vectors (idempotent), and the shared prefix lets us list/delete a document's chunks in Pinecone.

Token counts are estimated (~4 characters per token for English). Exact counts differ per
model's tokenizer, and chunk sizing doesn't need that precision.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from bank_assistant.knowledge.models import DocumentMetadata
from bank_assistant.knowledge.pdf_parser import ParsedDocument, ParsedSection

CHUNKER_VERSION = "1"  # bump when chunking logic changes, forcing re-ingestion


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    index: int
    text: str  # what gets embedded and indexed: header + body
    body: str  # section content only (for display)
    section: str  # human-readable section label(s), e.g. "Components > Payment Gateway"
    page_start: int
    page_end: int

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


class Chunker:
    def __init__(self, max_tokens: int = 220, overlap_tokens: int = 40) -> None:
        if overlap_tokens >= max_tokens:
            raise ValueError("overlap must be smaller than chunk size")
        self.max_tokens = max_tokens
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=max_tokens,
            chunk_overlap=overlap_tokens,
            length_function=estimate_tokens,
            separators=["\n\n", "\n", ". ", "; ", " ", ""],
            keep_separator="end",
        )

    def chunk(self, meta: DocumentMetadata, parsed: ParsedDocument) -> list[Chunk]:
        pieces = list(self._pieces(parsed.sections))
        header = f"[{meta.doc_id}] {meta.title} ({meta.document_type.value.replace('_', ' ')})"
        chunks: list[Chunk] = []
        for index, (sections, body) in enumerate(pieces):
            label = "; ".join(dict.fromkeys(" > ".join(s.heading_path) for s in sections))
            chunks.append(
                Chunk(
                    chunk_id=f"{meta.doc_id}#{index:03d}",
                    doc_id=meta.doc_id,
                    index=index,
                    text=f"{header}\nSection: {label}\n\n{body}",
                    body=body,
                    section=label,
                    page_start=min(s.page_start for s in sections),
                    page_end=max(s.page_end for s in sections),
                )
            )
        return chunks

    def _pieces(self, sections: list[ParsedSection]) -> list[tuple[list[ParsedSection], str]]:
        """Greedy packing of small sections; recursive splitting of large ones."""
        pieces: list[tuple[list[ParsedSection], str]] = []
        buffer: list[ParsedSection] = []

        def render(section: ParsedSection) -> str:
            return f"{' > '.join(section.heading_path)}\n{section.text}"

        def flush() -> None:
            if buffer:
                pieces.append((list(buffer), "\n\n".join(render(s) for s in buffer)))
                buffer.clear()

        for section in sections:
            size = estimate_tokens(render(section))
            if size > self.max_tokens:
                flush()
                for part in self._splitter.split_text(section.text):
                    pieces.append(([section], f"{' > '.join(section.heading_path)}\n{part}"))
                continue
            buffered = sum(estimate_tokens(render(s)) for s in buffer)
            if buffer and buffered + size > self.max_tokens:
                flush()
            buffer.append(section)
        flush()
        return pieces
