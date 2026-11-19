from pathlib import Path

import pytest

from themis.config import Settings


def test_defaults_point_at_local_dev_stack() -> None:
    settings = Settings(_env_file=None)

    assert settings.env == "dev"
    assert settings.database_url.hosts()[0]["host"] == "localhost"
    assert settings.data_dir == Path("data")
    assert settings.s3_bucket == "indian-supreme-court-judgments"


def test_environment_variables_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THEMIS_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("THEMIS_DATABASE_URL", "postgresql://u:p@db:5432/themis")

    settings = Settings(_env_file=None)

    assert settings.log_level == "DEBUG"
    assert settings.database_url.hosts()[0]["host"] == "db"


def test_invalid_log_level_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THEMIS_LOG_LEVEL", "LOUD")

    with pytest.raises(ValueError, match="log_level"):
        Settings(_env_file=None)
