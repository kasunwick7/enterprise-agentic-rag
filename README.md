# enterprise-agentic-rag

Enterprise AI assistant for a fictional bank (*Helix Commercial Bank*): LangGraph multi-agent
orchestration over hybrid RAG in Pinecone, with FastAPI, Streamlit, MCP tools, RBAC, guardrails
and LangSmith tracing. LLM providers (Gemini, OpenAI, Anthropic, Ollama) are swappable by
configuration.

> Status: **Phase 0 — foundations** (config, logging, errors, provider-agnostic LLM layer).
> Design decisions live in [`docs/adr/`](docs/adr/README.md).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). uv installs Python 3.12 for you.

```bash
uv sync                       # core deps + dev tools
cp .env.example .env          # then fill in GOOGLE_API_KEY (and others as needed)
uv run pytest -m "not integration"   # offline unit tests
uv run pytest -m integration         # live smoke tests against your configured LLMs
uv run pre-commit install            # lint/format/type-check on every commit
```

Optional providers: `uv sync --extra openai`, `--extra anthropic`, `--extra ollama`
(or `--all-extras`).

## Switching LLM providers

Code never names a model. It asks for a **slot** (`router`, `guard`, `worker`, `synthesizer`),
and each slot is configured in `.env`:

```bash
LLM__SYNTHESIZER__MODEL=anthropic:claude-sonnet-5-5
LLM__SYNTHESIZER__STRUCTURED_OUTPUT=native
LLM__FALLBACKS={"synthesizer":[{"model":"google_genai:gemini-3.5-flash-lite"}]}
```

See [ADR 003](docs/adr/003-llm-provider-abstraction.md) for the reasoning and the free-tier defaults.

## Layout

```
src/bank_assistant/
  config.py          typed settings (pydantic-settings), model slots
  errors.py          exception hierarchy -> RFC 9457 problem responses
  logging_setup.py   structlog JSON/console logging with secret redaction
  llm/
    registry.py      per-provider constructor arguments
    structured.py    native vs json_prompt structured output (validate-and-repair)
    factory.py       slot -> models with fallbacks applied correctly
tests/
  unit/              offline, fast (fake chat model)
  integration/       live provider smoke tests (-m integration)
docs/adr/            architecture decision records
```
