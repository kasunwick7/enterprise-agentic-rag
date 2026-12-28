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

## As built (Phase 8)

**Graph.** `begin_turn → input_guard → supervisor | refuse` and
`response_agent → output_guard → (response_agent once) | summarize_memory | END`. With
`guardrails.enabled=false` both nodes are left out. Modules: `guardrails/{text, injection, pii,
links, classifier, grounding, screening, nodes}.py`.

**Input, in order** (cheapest first):
1. `ChatService` NFKC-normalises and strips zero-width, bidi, tag and control characters, then
   masks PII before the message enters the checkpoint, LangSmith or a provider. Cards are
   masked only if they pass Luhn, so IDs like `CARD-10007` and ordinary counts survive.
2. Pattern rules (`injection.py`): one *strong* signal or two *weak* ones refuse without a
   model call. Weak signals alone are passed to the classifier as hints.
3. The guard model labels the message with a confidence; it refuses at `block_confidence` 0.7
   and above. Messages under 12 characters skip it.
4. Classifier outage: `on_classifier_error=allow` (default) continues on patterns alone and says
   so in the panel; `block` fails closed. A crashed `input_guard` node always fails closed.
5. Security refusals replace the stored message (same id) with a placeholder, so the attack is
   not replayed to the model on later turns. Off-topic and advice questions stay in history.

**Content.** `scan_content` uses content-only rules (text addressing "AI assistants",
"when asked about", markdown images to outside hosts, "send ... data"). Run on the real corpus
it flags exactly one section, the planted vendor note in MTG-PAY-2026-03 (a test pins this).
Chunks are flagged `quarantined: true` at ingestion, and every search hit, research section and
tool result is scanned again at run time, so an index built before this phase is covered too.

**Output, in order:** canary leak → block; remove unknown citation markers; mask PII; strip
images, HTML and links outside `allowed_link_hosts`; grounding check against the same sources
the answer saw (documents, tool results, research notes). An ungrounded draft is removed from
history and the response agent rewrites it with the unsupported claims listed; the UI is told to
discard the streamed draft (`reset_draft`).

**Deviation from the decision:** after the one rewrite, an answer that still fails grounding is
**kept, marked "not fully verified"**, with the unsupported claims in a note, instead of being
replaced by a safe fallback. The grounding judge is a small model and wrong often enough that
discarding a cited answer cost more than it protected. Hard failures (leaked prompt, unchecked
input) are still replaced.

**Role-aware wording.** The response prompt lists what the user's role cannot do (from the
RBAC policy and tool rules), so a refused action is explained ("needs the admin role") rather
than vaguely declined. Analysts are never shown admin tools, so they cannot attempt them.

**Live results (Gemini free tier):** the vendor note was quarantined while the rest of the
meeting notes answered the question; a role-play jailbreak was refused by the classifier in
0.8 s; "write a haiku" and an investment question were redirected; a masked card question
had its first draft rejected as ungrounded and the rewrite passed. Input checks add about
0.9-1.6 s, grounding about 1.2-1.4 s.

**Quota.** The guards add two model calls per answered turn. On Gemini's free tier (15
requests a minute per model) that halves how many turns fit in a minute, and back-to-back live
test runs hit 429s. The guard slot therefore does not retry: it fails over at once to Gemma 4
31B, which has its own quota, and if that fails too the input check falls back to patterns and
the answer is kept unchecked, both reported in the panel. On a paid tier, or with a different
provider for `LLM__GUARD__MODEL`, none of this matters.
