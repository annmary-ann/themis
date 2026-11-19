from pathlib import Path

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


class FakeBucket:
    """Serves one object over HEAD and GET, and counts downloads."""

    def __init__(self, body: bytes, etag: str, *, truncate: bool = False) -> None:
        self.body, self.etag, self.truncate, self.gets = body, etag, truncate, 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        headers = {"ETag": f'"{self.etag}"', "Content-Length": str(len(self.body))}
        if request.method == "HEAD":
            return httpx.Response(200, headers=headers)
        self.gets += 1
        body = self.body[: len(self.body) // 2] if self.truncate else self.body
        return httpx.Response(200, content=body, headers={"ETag": f'"{self.etag}"'})


def test_archive_is_downloaded_once_then_served_from_cache(tmp_path: Path) -> None:
    bucket = FakeBucket(b"archive-bytes" * 1000, "v1")
    dest = tmp_path / "year=2022" / "english.tar"

    with _source(httpx.MockTransport(bucket)) as source:
        first = source.download_archive("data/tar/year=2022/english/english.tar", dest)
        second = source.download_archive("data/tar/year=2022/english/english.tar", dest)

    assert (first.downloaded, second.downloaded) == (True, False)
    assert bucket.gets == 1
    assert dest.read_bytes() == bucket.body
    assert second.etag == "v1"
    assert second.size_bytes == len(bucket.body)


def test_changed_etag_triggers_a_fresh_download(tmp_path: Path) -> None:
    dest = tmp_path / "english.tar"
    with _source(httpx.MockTransport(FakeBucket(b"old", "v1"))) as source:
        source.download_archive("k", dest)
    bucket = FakeBucket(b"new!", "v2")

    with _source(httpx.MockTransport(bucket)) as source:
        result = source.download_archive("k", dest)

    assert result.downloaded
    assert dest.read_bytes() == b"new!"


def test_incomplete_download_leaves_no_file(tmp_path: Path) -> None:
    dest = tmp_path / "english.tar"

    with (
        _source(httpx.MockTransport(FakeBucket(b"0123456789", "v1", truncate=True))) as source,
        pytest.raises(OSError, match="incomplete download"),
    ):
        source.download_archive("k", dest)

    assert not dest.exists()
    assert not dest.with_name("english.tar.part").exists()
