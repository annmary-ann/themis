"""Database engine construction."""

from sqlalchemy import Engine, create_engine

from themis.config import Settings, get_settings


def sqlalchemy_url(settings: Settings) -> str:
    """Return the database URL with the psycopg 3 driver SQLAlchemy should use."""
    url = str(settings.database_url)
    scheme, _, rest = url.partition("://")
    if scheme in {"postgres", "postgresql"}:
        return f"postgresql+psycopg://{rest}"
    return url


def make_engine(settings: Settings | None = None) -> Engine:
    """Create an engine with pre-ping so dropped connections are replaced."""
    return create_engine(sqlalchemy_url(settings or get_settings()), pool_pre_ping=True)
