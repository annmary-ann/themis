"""Profile the Indian Supreme Court judgments dataset on AWS Open Data.

Reproduces the numbers in docs/data.md. Downloads only small files: the per-year
Parquet metadata, the per-year English archive indexes, and a handful of sample PDFs.

Run (works on any OS, including Windows with Smart App Control):
    uv run poe profile-corpus
"""

from __future__ import annotations

import itertools
import json
import re
import statistics
import sys
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import duckdb
import pymupdf

BUCKET = "https://indian-supreme-court-judgments.s3.amazonaws.com"
FIRST_YEAR, LAST_YEAR = 1950, 2026
SAMPLE_YEAR, SAMPLE_EVERY, SAMPLE_MAX = 2022, 60, 12
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
NUMBERED_PARAGRAPH = re.compile(r"(?m)^\s*(\d{1,3})\.\s")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 - fixed https bucket URL
        data: bytes = resp.read()
        return data


def download(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fetch(url))
    return dest


def list_keys(prefix: str) -> list[tuple[str, int]]:
    root = ET.fromstring(fetch(f"{BUCKET}/?list-type=2&max-keys=1000&prefix={prefix}"))  # noqa: S314 - trusted AWS listing
    return [
        (c.findtext("s3:Key", "", S3_NS), int(c.findtext("s3:Size", "0", S3_NS)))
        for c in root.findall("s3:Contents", S3_NS)
    ]


def main(cache: Path) -> None:
    meta_dir, idx_dir, pdf_dir = cache / "meta", cache / "idx", cache / "pdfs"
    english: dict[int, tuple[int, int]] = {}
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        download(
            f"{BUCKET}/metadata/parquet/year={year}/metadata.parquet", meta_dir / f"{year}.parquet"
        )
        index = json.loads(
            download(
                f"{BUCKET}/data/tar/year={year}/english/english.index.json",
                idx_dir / f"{year}.json",
            ).read_text()
        )
        english[year] = (index["file_count"], index["total_size"])

    con = duckdb.connect()
    con.read_parquet(f"{meta_dir.as_posix()}/*.parquet", union_by_name=True).create_view("raw")
    con.execute("CREATE VIEW m AS SELECT *, CAST(year AS INT) AS yr FROM raw")
    total = con.execute("SELECT count(*) FROM m").fetchone()
    print(f"Judgments in metadata (1950-{LAST_YEAR}): {total[0] if total else 0}")
    print(
        "Empty author_judge:",
        con.execute(
            "SELECT avg((author_judge IS NULL OR author_judge = '')::INT) FROM m"
        ).fetchone(),
    )
    print("Has a citation:", con.execute("SELECT avg((citation <> '')::INT) FROM m").fetchone())
    print(
        "Has a neutral citation (case_id like 'YYYY INSC N'):",
        con.execute(
            "SELECT avg((case_id LIKE '% INSC %')::INT) FROM m WHERE yr >= 2015"
        ).fetchone(),
    )

    print("\nyear  english_pdfs  english_archive_MB")
    for year in range(2010, LAST_YEAR + 1):
        count, size = english[year]
        print(f"{year}  {count:12}  {size / 1e6:18.0f}")

    def window(a: int, b: int) -> str:
        n = sum(english[y][0] for y in range(a, b + 1))
        mb = sum(english[y][1] for y in range(a, b + 1)) / 1e6
        return f"{n} judgments, {mb:,.0f} MB"

    print("\n2020-2024:", window(2020, 2024))
    print("2015-2024:", window(2015, 2024))
    print("2010-2024:", window(2010, 2024))
    print("All years:", window(FIRST_YEAR, LAST_YEAR))

    keys = [k for k, _ in list_keys(f"data/pdf/year={SAMPLE_YEAR}/english/")][::SAMPLE_EVERY][
        :SAMPLE_MAX
    ]
    pages: list[int] = []
    chars: list[int] = []
    paragraphs: list[int] = []
    matched: list[int] = []
    for key in keys:
        doc = pymupdf.open(download(f"{BUCKET}/{key}", pdf_dir / Path(key).name))
        text = "\n".join(page.get_text() for page in doc)
        nums = [int(n) for n in NUMBERED_PARAGRAPH.findall(text)]
        pages.append(doc.page_count)
        chars.append(len(text))
        paragraphs.append(sum(1 for a, b in itertools.pairwise(nums) if b == a + 1))
        matched.append(len(nums))
    print(f"\nSample of {len(keys)} PDFs from {SAMPLE_YEAR}:")
    print(f"  median pages {statistics.median(pages)}")
    print(f"  median characters {statistics.median(chars):,.0f}")
    print(f"  median numbered paragraphs: {statistics.median(paragraphs)} in strict sequence,")
    print(f"  {statistics.median(matched)} counting every line that starts with a number")
    print(f"  without a text layer (<500 chars): {sum(1 for c in chars if c < 500)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".cache/corpus-profile"))
