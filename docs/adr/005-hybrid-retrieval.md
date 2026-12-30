# ADR 005 — Hybrid retrieval on Pinecone

## Context
Enterprise questions mix semantic intent ("why do payments fail at month end?") with exact
tokens (incident ids, service names, error codes). Dense embeddings handle the former, keyword
(BM25) search the latter. The spec requires Pinecone, namespaces, metadata filtering, hybrid
retrieval and document attribution.

## Decision
- **Two indexes:** one dense (cosine), one sparse. Both are queried **in parallel**
  (`asyncio.gather`) and fused in our code. A single dotproduct sparse-dense index is possible,
  but separate indexes let us expose each score, choose the fusion method, and query one side
  when the other fails.
- **Our own BM25 sparse encoder** (hashed token ids, document-side term-frequency saturation,
  query-side IDF) so that the sparse dot product *is* the BM25 score. Corpus statistics are
  stored and must be refit when the corpus changes significantly. This is a documented trade-off.
- **Dense embeddings** from a configurable embedding model (default: Gemini embeddings reduced to
  768 dimensions).
- **Fusion:** default is a weighted combination of min-max-normalised scores,
  `α·dense + (1−α)·sparse`; Reciprocal Rank Fusion (RRF) is available as an option.
- **Reranking:** Pinecone-hosted reranker on the fused top-N; on failure we keep the fused order.
- **Namespaces by classification:** `public`, `internal`, `confidential`, `restricted`. The
  retriever only queries namespaces the caller is cleared for, so a filter bug cannot leak data.
- **Metadata filters** cover department, document type and date (stored as epoch seconds,
  because Pinecone range filters need numbers).
- **Filters focus, they never exclude** (added 30 December 2026): each filtered search the planner
  asks for also runs without its filters, and the reranker orders both sets together. Planners
  filter on the event in the question: "did the May 2025 outage have to be reported?" became a
  May-June date filter, which hid the April policy with the rule, and the assistant said the
  documents did not contain it. Evaluations had missed this because the planner happened to be
  down each time, and the fallback search uses no filters. The cost is one more search and rerank
  per filtered query.
- **Chunking:** split on markdown headings, then by size (~500 tokens, overlap ~60). Each chunk
  is prefixed with its heading path. Chunk ids are deterministic (`<doc_id>#<n>`), which makes
  ingestion idempotent.
- **Attribution:** every evidence item carries doc id, title, section, chunk id and all its
  scores (dense, sparse, fused, rerank).

## Consequences
- Two upserts and two queries per operation (the queries run in parallel).
- BM25 statistics drift as documents are added; re-ingestion refits them.
