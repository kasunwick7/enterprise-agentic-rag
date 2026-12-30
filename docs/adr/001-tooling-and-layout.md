# ADR 001 — Tooling and project layout

## Context
We need a reproducible Python environment that works the same on a Windows laptop, in CI and
inside Docker images, plus quality gates that catch mistakes before review.

## Decision
- **Python 3.12**, pinned in `.python-version`. Newer interpreters (3.14) are not yet a safe bet
  for every AI/ML wheel we depend on.
- **uv** for dependency resolution, the lockfile and virtualenvs. One `pyproject.toml`, one
  `uv.lock`; Docker images install from the lockfile with `uv sync --frozen`.
- **`src/` layout**, single package `bank_assistant` with several entrypoints (API, UI, MCP
  server, sandbox, ingestion CLI). One package keeps shared code (config, errors, schemas) in one
  place; each container only runs the entrypoint it needs.
- **pydantic-settings** for typed configuration; secrets are `SecretStr` so they never appear in
  logs or reprs.
- **structlog** emitting JSON in production and pretty console output in development, with
  context variables (`request_id`, `thread_id`, `user_id`) bound per request.
- **ruff** (lint + format), **mypy** (strict on our package), **pytest + pytest-asyncio**,
  **pre-commit**, **GitHub Actions** CI.
- **Conventional Commits** (`feat:`, `fix:`, `docs:` …) so the history reads as a changelog.

## Consequences
- Contributors need uv installed; everything else is driven from it.
- Strict mypy costs some annotation effort but catches the async/None bugs that are common in
  agent code.
