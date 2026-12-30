# Architecture

Three views, from the outside in: what runs where, what one question does, and what an agent may
touch. Each decision behind them has its own [ADR](adr/README.md).

## 1. The system

```mermaid
flowchart LR
    user([Employee's browser])

    subgraph front[front network]
        ui[Streamlit UI<br/>chat, activity panel]
        kc[Keycloak<br/>sign-in, roles]
    end

    subgraph core[API container]
        api[FastAPI<br/>JWT check, rate limit, SSE]
        agents[LangGraph<br/>agents and guardrails]
    end

    subgraph data[data network]
        pg[(Postgres + pgvector<br/>conversations, notes, ratings)]
        redis[(Redis<br/>token buckets, turn locks)]
    end

    subgraph tools[tools network, no internet]
        mcp[MCP server<br/>services, tickets, cards, audit]
    end

    sandbox[Python sandbox<br/>no network at all]
    subgraph cloud[External services]
        pine[(Pinecone<br/>dense + sparse, reranker)]
        llm[LLM provider<br/>Gemini, OpenAI, Anthropic, Ollama]
        ls[LangSmith<br/>traces, scores]
    end

    ingest[[Ingestion job<br/>PDF to embedded chunks]]

    user -->|OIDC + PKCE| kc
    user --> ui
    ui -->|access token, SSE| api
    ui -.->|token exchange| kc
    api -.->|public keys| kc
    api --> agents
    api --> redis
    agents --> pg
    agents -->|signed actor token| mcp
    agents -->|Unix socket| sandbox
    agents --> pine
    agents --> llm
    agents -.-> ls
    pine ---|filled by| ingest
```

| Container | Holds which secrets | Can reach |
|---|---|---|
| `ui` | its OIDC client secret | API, Keycloak |
| `api` | provider keys, database and Redis passwords, actor-token secret | everything except the host |
| `ingest` | the repository's `.env` (it uses the Gemini and Pinecone keys) | the internet |
| `mcp` | actor-token secret (to verify callers) | nothing |
| `sandbox` | none | nothing |

All of ours run without root on the host, with a read-only filesystem and no Linux capabilities
(the sandbox keeps three, to switch users and kill runs). See
[ADR 014](adr/014-containerised-deployment.md).

## 2. One question

```mermaid
flowchart TD
    start([question]) --> begin[begin_turn<br/>reset the turn's working state]
    begin --> guard{input_guard}
    guard -->|attack, harmful, off topic| refuse[refuse]
    guard -->|ok| recall[recall_memory]
    recall --> sup{{supervisor<br/>plan once, route, re-plan if weak}}

    sup --> ret[retrieval_agent<br/>hybrid search + rerank]
    ret --> sup
    sup --> res[research_agent<br/>recursive, see below]
    res --> sup
    sup --> tool[tool_agent<br/>MCP tools, Python]
    tool --> sup
    tool -->|wants to change data| appr[/approval<br/>waits for a person/]
    appr --> sup

    sup -->|enough evidence, or out of time| resp[response_agent<br/>streams a cited answer]
    resp --> out{output_guard<br/>citations, grounding, leaks, PII}
    out -->|unsupported claims, once| resp
    out --> save[save_memory]
    refuse --> done
    save --> sum[summarize_memory<br/>only when long]
    sum --> done([final answer])
```

**How agents work together.** Agents never call each other. Each one reads the shared state, adds
its evidence or results to it, and returns to the supervisor, which alone decides what happens
next. The plan is made once and executed by code, so a confused agent cannot send the turn
wandering.

**How a failure stays small.** A failure in one agent could spread: bad evidence, then a wrong
answer, then a wrong note about the user. It is stopped at each step:

| Where | What contains it |
|---|---|
| an outside call | hard timeout, circuit breaker, fallback model or index ([ADR 010](adr/010-streaming-ratelimit-resilience.md)) |
| an agent | its own error handler records a degraded step and returns to the supervisor |
| the turn | a time budget keeps the last 60 s for the answer |
| the answer | the output guard checks it against its sources and rewrites it once, or marks it |
| later turns | refused messages are withheld from memory; notes come only from the user's own words |

### Inside the research agent

```mermaid
flowchart LR
    q([broad question]) --> plan[plan<br/>the model writes a small<br/>Python program]
    plan --> explore[explore<br/>run it over the documents<br/>this user may read]
    explore --> dispatch{dispatch}
    dispatch -->|batch 1..n, in parallel| analyze[analyze<br/>one model call per batch]
    dispatch -->|slice still too large| delegate[delegate<br/>the same graph,<br/>one level deeper]
    analyze --> reduce[reduce<br/>merge, keep citations]
    delegate --> reduce
    reduce --> findings([cited findings])
```

The model never reads the collection. It writes the program that selects from it, and sees only
the selected sections, batch by batch ([ADR 006](adr/006-rlm-research-agent.md)).

## 3. A change that needs approval

```mermaid
sequenceDiagram
    actor A as Admin
    participant UI
    participant API
    participant G as Graph (tool_agent, approval)
    participant P as Postgres
    participant M as MCP server

    A->>UI: Block card CARD-10007
    UI->>API: POST /v1/chat/stream (access token)
    API->>API: verify token, spend 1 rate-limit token, lock the conversation
    API->>G: run the turn as this user
    G->>G: is this tool allowed for the role?
    G->>P: save the paused turn
    API-->>UI: approval (exact arguments)
    A->>UI: Approve
    UI->>API: POST /v1/threads/{id}/approval
    API->>G: resume
    G->>M: block_card + actor token (user, role, hash of the approved arguments)
    M->>M: check signature, role and hash, write the audit log
    M-->>G: blocked
    G-->>UI: final answer citing the result
```

The role is checked three times, by parts that do not trust each other: the planner is only shown
the tools the role allows, the executor checks again, and the MCP server checks for itself. The
model's words are never what grants access.
