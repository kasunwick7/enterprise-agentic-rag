"""Typed application configuration.

All configuration comes from environment variables (and a local ``.env`` file in development).
Nothing else in the codebase reads ``os.environ`` directly. That gives us one place to see every
knob, validation at startup instead of a crash mid-request, and secrets wrapped in ``SecretStr``
so they never leak into logs or tracebacks.

Nested settings use ``__`` as the delimiter, e.g.::

    LLM__SYNTHESIZER__MODEL=openai:gpt-5-mini
    LLM__ROUTER__TEMPERATURE=0
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    DEV = "dev"
    TEST = "test"
    PROD = "prod"


class ModelSlot(StrEnum):
    """A *role* an LLM plays. Code asks for a slot, never for a concrete model (ADR 003)."""

    ROUTER = "router"  # supervisor: intent + routing; fast, structured output
    GUARD = "guard"  # safety classification and grounding checks; fast, cheap
    WORKER = "worker"  # RLM batch analysis, summaries, tool calls; cheap, parallel
    MEMORY = "memory"  # what to note about the user; small structured calls after the answer
    SYNTHESIZER = "synthesizer"  # the final user-facing answer; best quality
    JUDGE = "judge"  # grades answers in the evaluation suite; never used in a chat turn


class StructuredOutputMethod(StrEnum):
    NATIVE = "native"  # the provider's own tool-calling / JSON-schema support
    JSON_PROMPT = "json_prompt"  # schema in the prompt, parse + validate + repair ourselves


class ModelSpec(BaseModel):
    """How to build one chat model."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(
        description="'<provider>:<model-name>', e.g. 'google_genai:gemini-3.5-flash-lite'"
    )
    # None = provider default. Some models (e.g. Gemini 3.5 Flash-Lite) use fixed sampling and
    # ignore temperature, so we only send it when explicitly set.
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout_s: float = Field(default=30.0, gt=0)
    # Kept low on purpose: retrying a dead provider for a long time delays the fallback model.
    max_retries: int = Field(default=1, ge=0, le=5)
    structured_output: StructuredOutputMethod = StructuredOutputMethod.NATIVE

    @field_validator("model")
    @classmethod
    def _provider_and_name(cls, value: str) -> str:
        provider, sep, name = value.partition(":")
        if not sep or not provider.strip() or not name.strip():
            raise ValueError("model must look like '<provider>:<model-name>'")
        return value.strip()

    @model_validator(mode="after")
    def _deadline_the_provider_accepts(self) -> ModelSpec:
        # The Gemini API answers 400 to every call with a shorter deadline. Better to refuse the
        # setting at startup than to lose one feature quietly.
        if self.provider == "google_genai" and self.timeout_s < 10:
            raise ValueError("Gemini requires timeout_s of at least 10")
        return self

    @property
    def provider(self) -> str:
        return self.model.partition(":")[0]

    @property
    def name(self) -> str:
        return self.model.partition(":")[2]


# Free-tier defaults (see ADR 003 for the reasoning).
_FLASH_LITE = "google_genai:gemini-3.5-flash-lite"
_GEMMA = "google_genai:gemma-4-31b-it"


class LLMSettings(BaseModel):
    router: ModelSpec = ModelSpec(model=_FLASH_LITE)
    # The guard runs twice per turn (input classifier, grounding check), so it fails over at
    # once rather than retrying: a 429 goes straight to Gemma, whose free quota is separate.
    guard: ModelSpec = ModelSpec(model=_FLASH_LITE, timeout_s=10.0, max_retries=0)
    worker: ModelSpec = ModelSpec(model=_FLASH_LITE)
    # Apart from the worker because it can have a backup: the worker calls tools, which Gemma
    # does unreliably, while this only needs JSON. Fails over at once, like the guard.
    memory: ModelSpec = ModelSpec(model=_FLASH_LITE, timeout_s=10.0, max_retries=0)
    # Flash-Lite writes the answer: measured 1-6 s per answer vs ~32 s for Gemma 4 31B, which
    # also failed with 503/504 in 2 of 3 live turns (ADR 003). Gemma is the fallback: its free
    # quota is separate, so it covers Flash-Lite rate limits.
    synthesizer: ModelSpec = ModelSpec(model=_FLASH_LITE, timeout_s=45.0)
    # A different model from the one being graded: models rate their own style too kindly. It
    # runs offline, so Gemma's slowness does not matter and chat quota is not spent on it.
    judge: ModelSpec = ModelSpec(
        model=_GEMMA,
        temperature=0.0,
        timeout_s=90.0,
        max_retries=0,  # the judge does its own, slower backoff
        structured_output=StructuredOutputMethod.JSON_PROMPT,
    )
    # Tried in order when the slot's primary model fails.
    fallbacks: dict[ModelSlot, list[ModelSpec]] = Field(
        default_factory=lambda: {
            # Without a backup, every planner 503 ("high demand", common on the free tier)
            # silently downgrades the turn to a plain search: no research, no tools.
            ModelSlot.ROUTER: [
                ModelSpec(
                    model=_GEMMA,
                    temperature=0.0,
                    timeout_s=30.0,
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                )
            ],
            ModelSlot.GUARD: [
                ModelSpec(
                    model=_GEMMA,
                    temperature=0.0,
                    timeout_s=12.0,
                    max_retries=0,
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                )
            ],
            ModelSlot.MEMORY: [
                ModelSpec(
                    model=_GEMMA,
                    temperature=0.0,
                    timeout_s=12.0,
                    max_retries=0,
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                )
            ],
            ModelSlot.SYNTHESIZER: [
                ModelSpec(
                    model=_GEMMA,
                    temperature=0.2,
                    timeout_s=90.0,
                    # Gemma's tool calling through the Gemini API is unreliable, so we do
                    # structured output ourselves (prompt + parse + validate).
                    structured_output=StructuredOutputMethod.JSON_PROMPT,
                )
            ],
        }
    )

    def spec_for(self, slot: ModelSlot) -> ModelSpec:
        spec: ModelSpec = getattr(self, slot.value)
        return spec

    def chain_for(self, slot: ModelSlot) -> list[ModelSpec]:
        """Primary model followed by its fallbacks."""
        return [self.spec_for(slot), *self.fallbacks.get(slot, [])]


class EmbeddingSettings(BaseModel):
    """Dense embedding model. Changing model or dimensions requires a new dense index."""

    model: str = "google_genai:gemini-embedding-2"
    # Matryoshka-style models can truncate vectors; 768 keeps most quality at 1/4 the storage.
    dimensions: int = Field(default=768, gt=0)
    batch_size: int = Field(default=50, gt=0, le=100)
    max_concurrency: int = Field(default=2, gt=0)  # parallel batches; free tiers are strict
    timeout_s: float = Field(default=60.0, gt=0)

    @property
    def provider(self) -> str:
        return self.model.partition(":")[0]

    @property
    def name(self) -> str:
        return self.model.partition(":")[2]


class PineconeSettings(BaseModel):
    cloud: str = "aws"
    region: str = "us-east-1"  # the region available on Pinecone's free Starter plan
    dense_index: str = "helix-kb-dense"
    sparse_index: str = "helix-kb-sparse"
    timeout_s: float = Field(default=20.0, gt=0)


class IngestionSettings(BaseModel):
    corpus_dir: Path = Path("data/corpus")
    processed_dir: Path = Path("data/processed")  # document store + BM25 statistics
    chunk_tokens: int = Field(default=220, gt=50)
    chunk_overlap_tokens: int = Field(default=40, ge=0)

    @property
    def catalog_path(self) -> Path:
        return self.corpus_dir / "catalog.json"

    @property
    def bm25_stats_path(self) -> Path:
        return self.processed_dir / "bm25_stats.json"

    @property
    def documents_dir(self) -> Path:
        return self.processed_dir / "documents"


class RetrievalSettings(BaseModel):
    """Hybrid search knobs (ADR 005). Tune with the retrieval eval: `uv run bank-search --eval`."""

    top_k: int = Field(default=6, gt=0, le=50)  # evidence chunks handed to the agent
    dense_candidates: int = Field(default=20, gt=0, le=100)  # per namespace
    sparse_candidates: int = Field(default=20, gt=0, le=100)
    fusion: Literal["weighted", "rrf"] = "weighted"
    alpha: float = Field(default=0.5, ge=0.0, le=1.0)  # weight of dense in weighted fusion
    rrf_k: int = Field(default=60, gt=0)
    rerank_enabled: bool = True
    rerank_model: str = "bge-reranker-v2-m3"
    rerank_candidates: int = Field(default=20, gt=0, le=100)
    rerank_timeout_s: float = Field(default=10.0, gt=0)
    query_cache_size: int = Field(default=256, ge=0)  # cached query embeddings


class GraphSettings(BaseModel):
    """Agent orchestration limits (ADR 004)."""

    max_steps: int = Field(default=4, gt=0, le=20)  # agent dispatches per turn
    max_replans: int = Field(default=1, ge=0, le=3)  # extra planner calls on weak evidence
    max_searches_per_step: int = Field(default=3, gt=0, le=6)
    max_evidence: int = Field(default=8, gt=0, le=30)  # chunks shown to the response agent
    # Evidence is "weak" when the best rerank score is below this (bge-reranker scale, 0-1).
    min_rerank_score: float = Field(default=0.05, ge=0.0, le=1.0)
    history_messages: int = Field(default=8, ge=0)  # recent messages shown to the LLMs
    recursion_limit: int = Field(default=30, gt=5)
    turn_timeout_s: float = Field(default=240.0, gt=0)  # whole turn, all nodes
    supervisor_timeout_s: float = Field(default=60.0, gt=0)
    retrieval_timeout_s: float = Field(default=60.0, gt=0)
    tools_timeout_s: float = Field(default=120.0, gt=0)  # one tool-agent step, all its calls
    max_research_evidence: int = Field(default=24, gt=0, le=40)  # sections cited by research
    response_timeout_s: float = Field(default=180.0, gt=0)
    # The turn's time budget (resilience/deadline.py): steps before the answer may only use the
    # time left minus this reserve, and the supervisor stops dispatching below min_step_s.
    answer_reserve_s: float = Field(default=60.0, ge=0)
    min_step_s: float = Field(default=10.0, ge=0)

    @model_validator(mode="after")
    def _reserve_fits_the_turn(self) -> Self:
        if self.answer_reserve_s >= self.turn_timeout_s * 0.8:
            raise ValueError("graph.answer_reserve_s must be under 80% of graph.turn_timeout_s")
        return self


class ResilienceSettings(BaseModel):
    """Circuit breakers and fault injection (ADR 010)."""

    breakers_enabled: bool = True
    failure_threshold: int = Field(default=3, ge=1, le=20)  # transient failures in a row
    recovery_s: float = Field(default=30.0, gt=0)  # pause before one trial call
    # Faults active at start-up, e.g. "retrieval.dense,mcp:timeout" (resilience/faults.py).
    # Dev and test only; an admin can also change them at run time in those environments.
    faults: str = ""
    slow_fault_s: float = Field(default=3.0, gt=0)

    @field_validator("faults")
    @classmethod
    def _valid_faults(cls, value: str) -> str:
        from bank_assistant.resilience.faults import parse_faults

        parse_faults(value)
        return value


class ResearchSettings(BaseModel):
    """The research agent (ADR 006): bounded recursion over the knowledge base."""

    enabled: bool = True
    max_depth: int = Field(default=2, ge=0, le=3)  # recursion levels below the first
    batch_chars: int = Field(default=4000, ge=100)  # text one analysis sub-call reads
    max_batches: int = Field(default=3, ge=1, le=10)  # sub-calls per level before delegating
    max_sections: int = Field(default=40, ge=1, le=200)  # working-set size of one program
    max_llm_calls: int = Field(default=16, ge=2, le=60)  # every research LLM call, all levels
    max_parallel: int = Field(default=3, ge=1, le=10)  # concurrent sub-calls (rate limits)
    max_search_calls: int = Field(default=4, ge=0, le=10)  # search() calls per program
    program_timeout_s: float = Field(default=15.0, gt=0)
    timeout_s: float = Field(default=180.0, gt=0)  # the whole research step


class GuardrailSettings(BaseModel):
    """Input and output guardrails (ADR 009)."""

    enabled: bool = True
    # The guard-model classifier on user input. Patterns always run; the classifier catches
    # paraphrased attacks they miss, at the cost of one fast model call per turn.
    input_classifier: bool = True
    classifier_min_chars: int = Field(default=12, ge=0)  # shorter inputs: patterns only
    block_confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    # When the classifier is unavailable: "allow" keeps the assistant usable (patterns still
    # block the obvious attacks); "block" refuses every unverified message.
    on_classifier_error: Literal["allow", "block"] = "allow"
    screen_content: bool = True  # quarantine documents/tool output that address the model
    mask_pii: bool = True
    allowed_link_hosts: list[str] = Field(default_factory=lambda: ["helix.internal"])
    grounding_check: bool = True  # guard model checks the answer against its sources
    max_regenerations: int = Field(default=1, ge=0, le=2)
    timeout_s: float = Field(default=20.0, gt=0)


class LongTermMemorySettings(BaseModel):
    """Notes about a user, kept between conversations (ADR 007)."""

    enabled: bool = True
    recall_k: int = Field(default=5, ge=0, le=20)  # facts and projects shown per turn
    max_preferences: int = Field(default=5, ge=0, le=20)  # always shown
    max_items: int = Field(default=100, ge=1, le=1000)  # per user; the oldest are dropped
    max_changes_per_turn: int = Field(default=3, ge=1, le=10)
    # Memory is a nicety: it may never hold up a turn for long.
    recall_timeout_s: float = Field(default=5.0, gt=0)
    save_timeout_s: float = Field(default=25.0, gt=0)  # both models get a try


class MemorySettings(BaseModel):
    """Conversation memory and the long-term store (ADR 007)."""

    checkpointer: Literal["memory", "sqlite", "postgres"] = "sqlite"
    sqlite_path: Path = Path("data/state/checkpoints.sqlite")
    # postgresql://user:password@host:5432/db (set by `bank-dev-setup` in infra/.env)
    postgres_url: SecretStr | None = None
    postgres_pool_size: int = Field(default=10, gt=0, le=100)
    # Long-term memory and feedback use the same backend as the checkpointer.
    store_path: Path = Path("data/state/memory.sqlite")
    store_pool_size: int = Field(default=5, gt=0, le=100)
    long_term: LongTermMemorySettings = LongTermMemorySettings()
    # Summarise older turns once the conversation exceeds this many (estimated) tokens.
    summarize_after_tokens: int = Field(default=3000, gt=200)
    keep_recent_messages: int = Field(default=4, ge=2)


class StaticUser(BaseModel):
    """A hard-coded user for development and tests (ADR 008). Disabled in production."""

    user_id: str
    username: str
    display_name: str
    role: Literal["viewer", "analyst", "admin"]
    department: str | None = None
    token: SecretStr


def _dev_users() -> list[StaticUser]:
    # Fictional staff (they also appear in the corpus). Tokens are public dev values: the
    # static provider is refused outside dev/test (see Settings validator).
    return [
        StaticUser(
            user_id="u-mei",
            username="mei.lin",
            display_name="Mei Lin",
            role="viewer",
            department="cards",
            token=SecretStr("dev-token-mei"),
        ),
        StaticUser(
            user_id="u-ruwan",
            username="ruwan.silva",
            display_name="Ruwan Silva",
            role="analyst",
            department="payments",
            token=SecretStr("dev-token-ruwan"),
        ),
        StaticUser(
            user_id="u-aisha",
            username="aisha.khan",
            display_name="Aisha Khan",
            role="admin",
            department="security",
            token=SecretStr("dev-token-aisha"),
        ),
    ]


class KeycloakSettings(BaseModel):
    """OIDC with Keycloak (ADR 008). The API only *validates* access tokens; the UI logs in."""

    # Public base URL: what browsers use, and the host inside every token's issuer.
    url: str = "http://localhost:8080"
    # How the API itself reaches Keycloak, if different (inside Compose: http://keycloak:8080).
    internal_url: str | None = None
    realm: str = "helix"
    audience: str = "helix-api"  # access tokens must be addressed to this API
    algorithms: list[str] = Field(default_factory=lambda: ["RS256"])
    leeway_s: int = Field(default=30, ge=0, le=300)  # tolerated clock skew
    jwks_ttl_s: float = Field(default=600.0, gt=0)  # refresh signing keys this often
    # An unknown key id triggers a refresh at most this often, so random tokens can't make
    # us hammer Keycloak.
    jwks_min_refresh_s: float = Field(default=30.0, ge=0)
    timeout_s: float = Field(default=5.0, gt=0)

    @property
    def issuer(self) -> str:
        return f"{self.url.rstrip('/')}/realms/{self.realm}"

    @property
    def jwks_url(self) -> str:
        base = (self.internal_url or self.url).rstrip("/")
        return f"{base}/realms/{self.realm}/protocol/openid-connect/certs"


class AuthSettings(BaseModel):
    provider: Literal["static", "keycloak"] = "static"
    static_users: list[StaticUser] = Field(default_factory=_dev_users)
    keycloak: KeycloakSettings = KeycloakSettings()


class RedisSettings(BaseModel):
    url: SecretStr | None = None  # redis://:password@localhost:6379/0
    timeout_s: float = Field(default=0.5, gt=0)  # every call is tiny; slow means unhealthy


class BucketSpec(BaseModel):
    """A token bucket: ``capacity`` requests in a burst, refilled at ``per_minute``."""

    capacity: float = Field(gt=0)
    per_minute: float = Field(gt=0)

    @property
    def refill_per_s(self) -> float:
        return self.per_minute / 60.0


RoleName = Literal["viewer", "analyst", "admin"]


def _default_buckets() -> dict[RoleName, BucketSpec]:
    return {
        "viewer": BucketSpec(capacity=5, per_minute=6),
        "analyst": BucketSpec(capacity=10, per_minute=12),
        "admin": BucketSpec(capacity=20, per_minute=30),
    }


class RateLimitSettings(BaseModel):
    """Per-user token buckets (ADR 010). A chat turn costs 1 token; cheap reads cost less."""

    enabled: bool = True
    backend: Literal["memory", "redis"] = "memory"
    buckets: dict[RoleName, BucketSpec] = Field(default_factory=_default_buckets)
    chat_cost: float = Field(default=1.0, gt=0)
    read_cost: float = Field(default=0.1, ge=0)
    # Redis unreachable: keep limiting with a per-process bucket, retrying Redis after this.
    redis_retry_after_s: float = Field(default=10.0, gt=0)

    @model_validator(mode="after")
    def _every_role_has_a_bucket(self) -> Self:
        missing = {"viewer", "analyst", "admin"} - set(self.buckets)
        if missing:
            raise ValueError(f"rate_limit.buckets is missing roles: {sorted(missing)}")
        too_small = [r for r, b in self.buckets.items() if b.capacity < self.chat_cost]
        if too_small:
            raise ValueError(f"bucket capacity below one chat turn for: {too_small}")
        return self


class McpSettings(BaseModel):
    """The enterprise MCP server (``uv run bank-mcp``) and how the assistant reaches it."""

    url: str = "http://127.0.0.1:8100/mcp"
    # Signs actor tokens (auth/actor.py); shared by the API and the MCP server only.
    actor_secret: SecretStr | None = None
    timeout_s: float = Field(default=15.0, gt=0)
    catalog_ttl_s: float = Field(default=300.0, gt=0)  # re-list the server's tools this often
    # --- server side ---
    host: str = "127.0.0.1"
    port: int = Field(default=8100, gt=0, lt=65536)
    db_path: Path = Path("data/state/enterprise.sqlite")


class SandboxSettings(BaseModel):
    """Where LLM-written analysis code runs (tools/sandbox.py)."""

    # docker: a throwaway container per run, started through the Docker CLI (the API runs on
    # the host). service: a sandbox container that is already running, reached over a Unix
    # socket (the API is itself a container; ADR 014). local: a subprocess with only static
    # checks, for development without Docker; refused in prod. disabled: no tool.
    mode: Literal["docker", "service", "local", "disabled"] = "docker"
    image: str = "helix-sandbox:2"
    docker_binary: str = "docker"
    socket_path: str = "/run/sandbox/sandbox.sock"
    timeout_s: float = Field(default=20.0, gt=0, le=120)
    memory: str = "256m"
    cpus: float = Field(default=0.5, gt=0, le=4)
    max_output_chars: int = Field(default=6000, gt=100)


class ToolSettings(BaseModel):
    enabled: bool = True
    max_calls_per_turn: int = Field(default=6, gt=0, le=20)  # tool calls one turn may make
    max_rounds: int = Field(default=4, gt=0, le=10)  # LLM <-> tools round trips per step
    max_result_chars: int = Field(default=6000, gt=200)  # what the LLM sees of one result
    approval_ttl_s: float = Field(default=900.0, gt=0)  # a pending action expires after this
    mcp: McpSettings = McpSettings()
    sandbox: SandboxSettings = SandboxSettings()


class ApiSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, gt=0, lt=65536)
    # The Streamlit UI calls the API from its server process, so browsers never call the API
    # directly and CORS stays closed by default.
    cors_origins: list[str] = Field(default_factory=list)
    max_body_bytes: int = Field(default=64_000, gt=1000)


class UISettings(BaseModel):
    api_base_url: str = "http://127.0.0.1:8000"
    request_timeout_s: float = Field(default=300.0, gt=0)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # infra/.env is generated by `bank-dev-setup` for the Docker services; the repo's own
        # .env is read last, so anything set there wins.
        env_file=("infra/.env", ".env"),
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",  # the .env may hold variables meant for other tools
    )

    # --- application -------------------------------------------------------
    environment: Environment = Environment.DEV
    app_name: str = "enterprise-agentic-rag"
    # A fictional bank. The assistant must never impersonate a real institution.
    bank_name: str = "Helix Commercial Bank"

    # --- logging -----------------------------------------------------------
    log_level: str = "INFO"
    # None = decide from environment (JSON in prod, pretty console otherwise).
    log_json: bool | None = None

    # --- LLM providers -----------------------------------------------------
    llm: LLMSettings = LLMSettings()
    google_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"

    # --- knowledge base ----------------------------------------------------
    embedding: EmbeddingSettings = EmbeddingSettings()
    pinecone: PineconeSettings = PineconeSettings()
    pinecone_api_key: SecretStr | None = None
    ingestion: IngestionSettings = IngestionSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    graph: GraphSettings = GraphSettings()
    memory: MemorySettings = MemorySettings()
    auth: AuthSettings = AuthSettings()
    tools: ToolSettings = ToolSettings()
    research: ResearchSettings = ResearchSettings()
    guardrails: GuardrailSettings = GuardrailSettings()
    resilience: ResilienceSettings = ResilienceSettings()
    redis: RedisSettings = RedisSettings()
    rate_limit: RateLimitSettings = RateLimitSettings()
    api: ApiSettings = ApiSettings()
    ui: UISettings = UISettings()

    # --- observability -----------------------------------------------------
    langsmith_api_key: SecretStr | None = None
    langsmith_tracing: bool = False
    langsmith_project: str = "enterprise-agentic-rag"

    @field_validator("log_level")
    @classmethod
    def _valid_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"unknown log level {value!r}")
        return level

    @model_validator(mode="after")
    def _tracing_needs_key(self) -> Self:
        if self.langsmith_tracing and self.langsmith_api_key is None:
            raise ValueError("LANGSMITH_TRACING=true requires LANGSMITH_API_KEY")
        return self

    @model_validator(mode="after")
    def _no_static_users_in_prod(self) -> Self:
        if self.environment is Environment.PROD and self.auth.provider == "static":
            raise ValueError("the static auth provider (hard-coded users) is for dev/test only")
        return self

    @model_validator(mode="after")
    def _no_unsandboxed_code_in_prod(self) -> Self:
        if self.environment is Environment.PROD and self.tools.sandbox.mode == "local":
            raise ValueError("TOOLS__SANDBOX__MODE=local runs code without isolation: dev only")
        return self

    @model_validator(mode="after")
    def _no_fault_injection_in_prod(self) -> Self:
        if self.environment is Environment.PROD and self.resilience.faults:
            raise ValueError("RESILIENCE__FAULTS injects failures on purpose: dev/test only")
        return self

    @property
    def fault_injection_allowed(self) -> bool:
        return self.environment is not Environment.PROD

    @model_validator(mode="after")
    def _backends_need_urls(self) -> Self:
        if self.memory.checkpointer == "postgres" and self.memory.postgres_url is None:
            raise ValueError("MEMORY__CHECKPOINTER=postgres requires MEMORY__POSTGRES_URL")
        if self.rate_limit.backend == "redis" and self.redis.url is None:
            raise ValueError("RATE_LIMIT__BACKEND=redis requires REDIS__URL")
        return self

    @property
    def use_json_logs(self) -> bool:
        if self.log_json is not None:
            return self.log_json
        return self.environment is Environment.PROD


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded once. Tests build ``Settings(...)`` directly instead."""
    return Settings()
