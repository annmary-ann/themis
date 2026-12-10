"""Application settings, read from environment variables prefixed with ``THEMIS_``.

Every setting is documented in ``.env.example``. Values in a local ``.env`` file are
also read, which is convenient for development; real secrets never go in the repo.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PostgresDsn, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
# Kept in step with themis.retrieval.strategies.STRATEGIES (a test checks).
SearchStrategy = Literal["fulltext", "vector", "hybrid", "hybrid-rerank"]


class Settings(BaseSettings):
    """Typed configuration for every Themis component."""

    model_config = SettingsConfigDict(
        env_prefix="THEMIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "test", "prod"] = "dev"
    log_level: LogLevel = "INFO"
    log_format: Literal["text", "json"] = Field(
        default="text",
        description="text for people, json for one machine-readable object per line.",
    )
    reports_dir: Path = Field(
        default=Path("reports"),
        description="Where `themis ingest` writes ingest-<date>.md.",
    )

    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql://themis:themis@localhost:5433/themis"),
        description="Postgres connection string (pgvector must be installed).",
    )
    data_dir: Path = Field(
        default=Path("data"),
        description="Where downloaded PDFs and extracted text are cached.",
    )
    s3_bucket: str = Field(
        default="indian-supreme-court-judgments",
        description="AWS Open Data bucket with the judgments (read anonymously).",
    )
    corpus_year_start: int = Field(
        default=2015,
        ge=1950,
        description="First judgment year to ingest (inclusive). See docs/data.md.",
    )
    corpus_year_end: int = Field(
        default=2024,
        le=2100,
        description="Last judgment year to ingest (inclusive). See docs/data.md.",
    )

    download_concurrency: int = Field(
        default=3,
        ge=1,
        le=8,
        description="How many yearly archives to download at once.",
    )

    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Local embedding model (see themis.embedding.local.MODELS and ADR-0008).",
    )
    embedding_batch_size: int = Field(
        default=16,
        ge=1,
        le=256,
        description="Texts per model call. Small batches waste less time on padding on CPU.",
    )
    embedding_threads: int | None = Field(
        default=None,
        ge=1,
        description="CPU threads for the embedding model (default: all cores).",
    )

    rerank_model: str = Field(
        default="Xenova/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder for the hybrid-rerank strategy (themis.retrieval."
        "cross_encoder.MODELS, ADR-0012).",
    )
    rerank_depth: int = Field(
        default=20,
        ge=1,
        le=200,
        description="How many fused candidates the reranker reads (20: the most the CPU "
        "reranker scores within the default budget; the retrieval eval, #16).",
    )
    rerank_max_tokens: int = Field(
        default=256,
        ge=32,
        le=512,
        description="Question + paragraph are cut to this many tokens for reranking.",
    )
    rerank_budget_ms: float = Field(
        default=1500,
        ge=0,
        description="Stop reranking after this long; unscored candidates keep their fused "
        "order. 0 = no budget. To switch reranking off, use the hybrid strategy.",
    )

    search_strategy: SearchStrategy = Field(
        default="hybrid-rerank",
        description="What the API's /ask searches with, and /search's default (ADR-0002; "
        "chosen by the retrieval eval, #16).",
    )

    # ---------- API (#20, #21) ----------
    api_keys: SecretStr = Field(
        default=SecretStr(""),
        description="Comma-separated API keys, each at least 16 characters. Empty: the API "
        "is open (development only; refused when THEMIS_ENV=prod).",
    )
    api_ask_per_minute: int = Field(
        default=6, ge=1, description="Answers per caller per minute (each costs model calls)."
    )
    api_reads_per_minute: int = Field(
        default=120, ge=1, description="Search and lookup requests per caller per minute."
    )
    api_max_body_bytes: int = Field(
        default=16_384, ge=1024, description="Larger request bodies are refused (413)."
    )
    api_ask_timeout_s: float = Field(
        default=300.0, gt=0, description="An answer not finished by then ends with an error."
    )
    api_heartbeat_s: float = Field(
        default=15.0,
        ge=0,
        description="While an answer step runs, /ask sends a keep-alive comment this often, "
        "so proxies keep the connection open. 0 = never.",
    )
    api_statement_timeout_ms: int = Field(
        default=10_000,
        ge=0,
        description="Postgres cancels API queries running longer; 0 = no limit.",
    )

    @property
    def api_key_set(self) -> frozenset[str]:
        keys = self.api_keys.get_secret_value().split(",")
        return frozenset(k.strip() for k in keys if k.strip())

    @model_validator(mode="after")
    def _keys_long_enough(self) -> Self:
        if any(len(k) < 16 for k in self.api_key_set):
            raise ValueError("every THEMIS_API_KEYS key needs at least 16 characters")
        return self

    # ---------- citation verifier (ADR-0004, #19); it can't be switched off ----------
    verify_model: str = Field(
        default="Xenova/nli-deberta-v3-xsmall",
        description="NLI cross-encoder (ONNX) that scores whether a paragraph entails a sentence.",
    )
    verify_pass_at: float = Field(
        default=0.7,
        ge=0,
        le=1,
        description="Entailment at or above this: supported, without asking the judge.",
    )
    verify_fail_below: float = Field(
        default=0.2,
        ge=0,
        le=1,
        description="Entailment below this: unsupported, without asking the judge. Scores "
        "in between go to the LLM judge.",
    )
    verify_veto_model: str = Field(
        default="Xenova/DeBERTa-v3-base-mnli-fever-anli",
        description="Larger NLI model that rereads a passing multi-sentence window one "
        "sentence at a time and can only remove a citation: a sentence that contradicts "
        "the claim, with none supporting it (#100). Empty: no second reading.",
    )

    # ---------- language model (ADR-0003, #17) ----------
    llm_provider: Literal["local", "hosted", "fake"] = Field(
        default="local",
        description="local = Ollama on this machine; hosted = any OpenAI-compatible "
        "chat API (THEMIS_HOSTED_URL); fake = scripted replies, no model.",
    )
    llm_model: str = Field(default="qwen2.5:3b", description="Model name as the provider knows it.")
    ollama_url: str = Field(
        default="http://localhost:11434",
        description="Ollama's API. From a container: http://host.docker.internal:11434.",
    )
    ollama_think: bool = Field(
        default=False,
        description="Let reasoning models (deepseek-r1, hybrid qwen3) think before answering. "
        "Off is much faster on a CPU and keeps replies to the requested JSON. Thinking-only "
        "models (Ollama's qwen3:4b is Qwen3-4B-Thinking-2507) can't switch it off: their "
        "reasoning then lands in the answer, so use an instruct build (qwen3:4b-instruct).",
    )
    ollama_num_ctx: int = Field(
        default=8192,
        ge=2048,
        description="Context window in tokens for Ollama models. Ollama's default (4096) is "
        "too small for a re-ask that carries the sources and a long draft.",
    )
    hosted_url: str = Field(
        default="",
        description="Base URL of an OpenAI-compatible API, up to and including /v1 "
        "(it must serve /chat/completions). Used when llm_provider is hosted.",
    )
    hosted_api_key: SecretStr = Field(
        default=SecretStr(""), description="Bearer token for hosted_url, if it needs one."
    )
    hosted_price_in: float = Field(
        default=0.0, ge=0, description="US dollars per million input tokens (hosted)."
    )
    hosted_price_out: float = Field(
        default=0.0, ge=0, description="US dollars per million output tokens (hosted)."
    )
    llm_timeout_s: float = Field(default=120.0, gt=0, description="Per-call timeout.")
    llm_max_attempts: int = Field(
        default=3, ge=1, le=10, description="Attempts for timeouts, overload and 5xx errors."
    )
    llm_cache: Literal["off", "read-write", "replay"] = Field(
        default="off",
        description="Response cache: read-write records and reuses replies; replay only "
        "reuses them and fails on a miss (tests and CI).",
    )
    llm_cache_dir: Path = Field(
        default=Path(".cache/llm"), description="Where cached responses are stored."
    )

    @model_validator(mode="after")
    def _check_year_range(self) -> Self:
        if self.corpus_year_start > self.corpus_year_end:
            msg = (
                f"corpus_year_start ({self.corpus_year_start}) must not be after "
                f"corpus_year_end ({self.corpus_year_end})"
            )
            raise ValueError(msg)
        return self

    @property
    def corpus_years(self) -> range:
        """The judgment years to ingest, inclusive of both ends."""
        return range(self.corpus_year_start, self.corpus_year_end + 1)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
