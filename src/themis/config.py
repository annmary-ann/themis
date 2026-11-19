"""Application settings, read from environment variables prefixed with ``THEMIS_``.

Every setting is documented in ``.env.example``. Values in a local ``.env`` file are
also read, which is convenient for development; real secrets never go in the repo.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PostgresDsn
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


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

    database_url: PostgresDsn = Field(
        default=PostgresDsn("postgresql://themis:themis@localhost:5432/themis"),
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


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, loaded once."""
    return Settings()
