import httpx
import pytest

from themis.config import Settings
from themis.ingest.source import DatasetSource


def _source(handler: httpx.MockTransport) -> DatasetSource:
    return DatasetSource("https://bucket.example/", client=httpx.Client(transport=handler))


def test_fetch_returns_content_and_unquoted_etag() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, content=b"parquet-bytes", headers={"ETag": '"abc123"'})

    with _source(httpx.MockTransport(handler)) as source:
        file = source.fetch(DatasetSource.metadata_key(2022))

    assert seen == ["https://bucket.example/metadata/parquet/year=2022/metadata.parquet"]
    assert file.content == b"parquet-bytes"
    assert file.etag == "abc123"
    assert file.size_bytes == len(b"parquet-bytes")


def test_fetch_raises_on_missing_object() -> None:
    with (
        _source(httpx.MockTransport(lambda _: httpx.Response(404))) as source,
        pytest.raises(httpx.HTTPStatusError),
    ):
        source.fetch("metadata/parquet/year=1800/metadata.parquet")


def test_from_settings_uses_the_public_bucket() -> None:
    source = DatasetSource.from_settings(Settings(_env_file=None))

    assert source.base_url == "https://indian-supreme-court-judgments.s3.amazonaws.com"
    source.close()
