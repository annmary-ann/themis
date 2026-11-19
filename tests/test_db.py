import pytest

from themis.config import Settings
from themis.db import sqlalchemy_url


@pytest.mark.parametrize("scheme", ["postgresql", "postgres"])
def test_url_uses_psycopg3_driver(monkeypatch: pytest.MonkeyPatch, scheme: str) -> None:
    monkeypatch.setenv("THEMIS_DATABASE_URL", f"{scheme}://u:p@db:5432/themis")

    url = sqlalchemy_url(Settings(_env_file=None))

    assert url.startswith("postgresql+psycopg://u:p@db:5432/themis")
