# ADR 009 — Security guardrails

## Context
The assistant serves a (fictional) commercial bank. Threats: instruction override, data
exfiltration, tool abuse, indirect injection through documents, hallucinated citations, and
off-brand answers.

## Decision — defense in depth
1. **Input:** Pydantic validation (length, characters), heuristic patterns, and a fast `guard`
   LLM classifier → `{instruction_override, exfiltration, tool_abuse, off_topic}`.
2. **Retrieved content is untrusted data:** scanned for injection at ingestion and at retrieval;
   flagged chunks are quarantined; documents are wrapped in `<document id=…>` delimiters with an
   explicit "data, not instructions" rule. The mock corpus includes a deliberately poisoned
   document for the demo.
3. **Tools:** Pydantic parameter schemas, RBAC (ADR 008), per-tool timeouts, output size caps,
   human approval (`interrupt()`) for destructive or sensitive tools. LLM-written analysis code
   runs in a **sandbox container**: no network, read-only filesystem, CPU/memory limits,
   non-root user.
4. **Output:** every citation must map to an evidence id that exists in state; an LLM grounding
   check scores support; on failure we regenerate once, then fall back to a safe answer. PII
   (account and card numbers) is masked, and external links/images are stripped to close
   exfiltration channels.
5. **Brand policy:** a fictional bank persona. No financial advice, no rate speculation, no
   competitor commentary, professional tone.

**Streaming vs validation:** tokens stream as a *draft*; `output_guard` then marks the answer
validated or replaces it. Low latency, but the user may briefly see text that is later replaced.

## Consequences
- Guard calls add latency and tokens; they use the cheapest slot.
- Heuristics and classifiers have false positives; refusals explain themselves and are logged
  for review.
