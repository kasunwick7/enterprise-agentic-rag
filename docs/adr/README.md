# Architecture Decision Records

Each ADR records one decision: the context that forced it, what we chose, and what it costs us.
Format: *Context → Decision → Consequences*. ADRs are immutable once accepted; a changed mind
gets a new ADR that supersedes the old one.

| #   | Decision                                                        | Status   |
|-----|-----------------------------------------------------------------|----------|
| 001 | [Tooling and project layout](001-tooling-and-layout.md)         | Accepted |
| 002 | [Ports and adapters](002-ports-and-adapters.md)                 | Accepted |
| 003 | [Provider-agnostic LLM layer](003-llm-provider-abstraction.md)  | Accepted |
| 004 | [Hand-built LangGraph supervisor graph](004-langgraph-supervisor.md) | Accepted |
| 005 | [Hybrid retrieval on Pinecone](005-hybrid-retrieval.md)         | Accepted |
| 006 | [Recursive Language Model research agent](006-rlm-research-agent.md) | Accepted |
| 007 | [Memory design](007-memory.md)                                  | Accepted |
| 008 | [Authentication and RBAC](008-auth-and-rbac.md)                 | Accepted |
| 009 | [Security guardrails](009-guardrails.md)                        | Accepted |
| 010 | [Streaming, rate limiting and resilience](010-streaming-ratelimit-resilience.md) | Accepted |
| 011 | [Local infrastructure with Docker Compose](011-local-infrastructure.md) | Accepted |
| 012 | [Enterprise tools, the analysis sandbox and human approval](012-tools-sandbox-approval.md) | Accepted |
| 013 | [Feedback loop and evaluation](013-feedback-and-evaluation.md) | Accepted |
| 014 | [Containerised deployment](014-containerised-deployment.md) | Accepted |
