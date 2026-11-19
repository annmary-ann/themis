"""Anonymous HTTPS access to the judgments dataset on AWS Open Data."""

import json
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx

from themis.config import Settings

DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
CHUNK_BYTES = 1 << 20


@dataclass(frozen=True, slots=True)
class SourceFile:
    """One downloaded object, with what's needed to record which snapshot was read."""

    key: str
    etag: str | None
    content: bytes

    @property
    def size_bytes(self) -> int:
        return len(self.content)


@dataclass(frozen=True, slots=True)
class CachedArchive:
    """A source archive on local disk, and whether this run had to download it."""

    key: str
    etag: str | None
    size_bytes: int
    path: Path
    downloaded: bool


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

    @staticmethod
    def english_archive_key(year: int) -> str:
        return f"data/tar/year={year}/english/english.tar"

    def _url(self, key: str) -> str:
        return f"{self.base_url}/{key}"

    def fetch(self, key: str) -> SourceFile:
        response = self._client.get(self._url(key))
        response.raise_for_status()
        return SourceFile(key=key, etag=_etag(response), content=response.content)

    def head(self, key: str) -> tuple[str | None, int]:
        """Return the object's ETag and size without downloading it."""
        response = self._client.head(self._url(key))
        response.raise_for_status()
        return _etag(response), int(response.headers.get("content-length", "0"))

    def download_archive(self, key: str, dest: Path) -> CachedArchive:
        """Stream ``key`` to ``dest``, unless a cached copy with the same ETag and size exists.

        The ETag is kept in a sidecar file so a later run can tell whether the source
        changed. Downloads go to a ``.part`` file and are renamed only once complete.
        """
        etag, size = self.head(key)
        sidecar = dest.with_name(dest.name + ".etag")
        if dest.exists() and dest.stat().st_size == size and _read_sidecar(sidecar) == etag:
            return CachedArchive(key, etag, size, dest, downloaded=False)

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        with self._client.stream("GET", self._url(key)) as response, part.open("wb") as out:
            response.raise_for_status()
            for chunk in response.iter_bytes(CHUNK_BYTES):
                out.write(chunk)
        written = part.stat().st_size
        if written != size:
            part.unlink()
            msg = f"incomplete download of {key}: got {written} of {size} bytes"
            raise OSError(msg)
        part.replace(dest)
        sidecar.write_text(json.dumps({"etag": etag}))
        return CachedArchive(key, etag, size, dest, downloaded=True)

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


def _etag(response: httpx.Response) -> str | None:
    etag = response.headers.get("etag")
    return etag.strip('"') if etag else None


def _read_sidecar(path: Path) -> str | None:
    try:
        value = json.loads(path.read_text()).get("etag")
    except (OSError, ValueError, AttributeError):
        return None
    return value if isinstance(value, str) else None
