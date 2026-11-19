"""Anonymous HTTPS access to the judgments dataset on AWS Open Data."""

from dataclasses import dataclass
from types import TracebackType
from typing import Self

import httpx

from themis.config import Settings

DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=10.0)


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One downloaded object, with what's needed to record which snapshot was read."""

    key: str
    etag: str | None
    content: bytes

    @property
    def size_bytes(self) -> int:
        return len(self.content)


class DatasetSource:
    """Reads objects from the public S3 bucket over HTTPS. No AWS credentials needed."""

    def __init__(self, base_url: str, client: httpx.Client | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(
            timeout=DEFAULT_TIMEOUT,
            transport=httpx.HTTPTransport(retries=3),
            follow_redirects=True,
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(f"https://{settings.s3_bucket}.s3.amazonaws.com")

    @staticmethod
    def metadata_key(year: int) -> str:
        return f"metadata/parquet/year={year}/metadata.parquet"

    def fetch(self, key: str) -> SourceFile:
        response = self._client.get(f"{self.base_url}/{key}")
        response.raise_for_status()
        etag = response.headers.get("etag")
        return SourceFile(key=key, etag=etag.strip('"') if etag else None, content=response.content)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
