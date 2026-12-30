# syntax=docker/dockerfile:1
# One image for every Python service of the assistant (API, UI, MCP server, ingestion); Compose
# picks the command. Build from the repository root:
#   docker build -f infra/app/Dockerfile -t helix-assist:1 .

# ---- build: resolve and install exactly what uv.lock says ----
FROM python:3.12-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# Dependencies first: this layer is rebuilt only when the lock file changes, not on every edit.
# All provider extras are included, so switching LLM provider is configuration, not a rebuild.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --all-extras --no-install-project
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --all-extras --no-editable

# ---- runtime: no compiler, no uv, no source tree, not root ----
FROM python:3.12-slim
RUN groupadd --gid 10001 helix \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /app --shell /usr/sbin/nologin helix
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY data/corpus ./data/corpus
COPY .streamlit/config.toml ./.streamlit/config.toml
# Named volumes take their first contents and owner from here.
RUN install -d -o helix -g helix data/processed data/state
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
CMD ["bank-api"]
