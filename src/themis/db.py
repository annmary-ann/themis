"""Database engine construction."""

from typing import Any

from sqlalchemy import Engine, create_engine

from themis.config import Settings, get_settings


def sqlalchemy_url(settings: Settings) -> str:
    """Return the database URL with the psycopg 3 driver SQLAlchemy should use."""
    url = str(settings.database_url)
    scheme, _, rest = url.partition("://")
    if scheme in {"postgres", "postgresql"}:
        return f"postgresql+psycopg://{rest}"
    return url


def make_engine(
    settings: Settings | None = None, statement_timeout_ms: int | None = None
) -> Engine:
    """Create an engine with pre-ping so dropped connections are replaced.

    ``statement_timeout_ms`` makes Postgres cancel any statement that runs longer (the
    API sets it so one slow search can't hold a connection; ingest doesn't)."""
    connect_args: dict[str, Any] = {}
    if statement_timeout_ms:
        connect_args["options"] = f"-c statement_timeout={statement_timeout_ms}"
    return create_engine(
        sqlalchemy_url(settings or get_settings()), pool_pre_ping=True, connect_args=connect_args
    )
