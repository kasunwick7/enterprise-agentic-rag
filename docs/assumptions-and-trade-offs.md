# Assumptions and trade-offs

The short version. Each row links to the ADR with the reasoning.

## Assumptions

- **The bank is fictional.** Helix Commercial Bank, its staff, documents, cards and incidents are
  generated. The assistant never speaks for a real institution.
- **Users are employees** who sign in through the bank's identity provider. There is no public
  access, so the limits protect cost and fairness more than they fight abuse.
- **Documents are digital PDFs with metadata** (owner, department, access level). Scans would need
  OCR first; the parser does not do it.
- **Documents may be hostile.** Vendor notes and e-mails end up in knowledge bases, so everything
  retrieved is treated as data that might try to give orders.
- **Documents and questions are in English.** Dense search copes with other languages; BM25 and the
  injection patterns are English only.
- **Free-tier models are enough** to prove the design. Every model is a setting.

## Trade-offs

| Decision | What it costs | Why anyway |
|---|---|---|
| [Hand-built supervisor graph](adr/004-langgraph-supervisor.md) instead of a prebuilt agent | more code | every step is visible, testable and has its own failure handling |
| [Plan once, run the plan in code](adr/004-langgraph-supervisor.md) | less adaptive than an agent that decides after every step | fewer model calls, predictable turns, no wandering |
| [Separate dense and sparse indexes](adr/005-hybrid-retrieval.md) | two writes and two queries | each is tuned, measured and can fail on its own |
| [Rerank the merged candidates](adr/005-hybrid-retrieval.md) | one more call per search | the best passage moves to the top (MRR 0.97 to 1.00 on our cases) |
| [Generated search programs](adr/006-rlm-research-agent.md) run in our own small interpreter | supports only part of Python | the program can reach nothing but the documents the user may read |
| [One slow, careful answer](adr/009-guardrails.md): input check, grounding check, one rewrite | seconds per question | a wrong answer with a confident citation costs a bank more than a slow one |
| [The answer streams before it is checked](adr/010-streaming-ratelimit-resilience.md) | a draft can change at the end | waiting in silence for 20 s feels broken; the final event is authoritative |
| [Input guard allows when its model is down](adr/009-guardrails.md) | paraphrased attacks may pass during an outage | patterns still run and permissions do not depend on the guard; `block` is one setting away |
| [Rate limits fall back to one process](adr/010-streaming-ratelimit-resilience.md) without Redis | limits are per replica meanwhile | still limited, instead of open or shut |
| [The person who asks also approves](adr/012-tools-sandbox-approval.md) | not four-eyes | the flow is the same; only the check of who may approve would change |
| [Feedback never changes prompts by itself](adr/013-feedback-and-evaluation.md) | improvement needs a person | one annoyed user must not retune the bank's assistant |
| [Sandbox as a long-running container](adr/014-containerised-deployment.md) | runs share a container | the API does not need the Docker socket |

## Known limits

- **Speed and availability depend on the free tier.** A question takes 20 s at the median, and the
  fallback model is often overloaded. The system says when it degraded.
- **The evaluation set is small.** It catches broken behaviour, not small quality changes.
- **Model-based guards make mistakes.** The input classifier once refused half of the honest
  requests to "calculate this with Python"; it was found by using the system, not by the tests, and
  is now a test case. Permissions are enforced by code for this reason.
- **Traces contain questions and document text.** PII is masked first, but a real bank would need
  self-hosted tracing or a contract that covers it.
- **Research relies on document metadata** to select sections. Poorly labelled documents are found
  by search, but not by a program that filters on type or date.
