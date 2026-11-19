import io
import tarfile
from pathlib import Path

import pypdfium2 as pdfium
import pytest

from themis.ingest import text as text_stage
from themis.ingest.text import (
    Failure,
    TextReport,
    YearStats,
    extract_text,
    iter_archive_pdfs,
    source_path_for,
)

FIXTURES = Path(__file__).parent.parent / "fixtures"
REAL_PDF = (FIXTURES / "2022_17_840_844_EN.pdf").read_bytes()


def blank_pdf(pages: int = 1) -> bytes:
    document = pdfium.PdfDocument.new()
    for _ in range(pages):
        document.new_page(595, 842)
    buffer = io.BytesIO()
    document.save(buffer)
    document.close()
    return buffer.getvalue()


def make_tar(path: Path, members: dict[str, bytes], *, with_dir: bool = False) -> Path:
    with tarfile.open(path, "w") as archive:
        if with_dir:
            info = tarfile.TarInfo("english")
            info.type = tarfile.DIRTYPE
            archive.addfile(info)
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return path


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("2022_17_840_844_EN.pdf", "2022_17_840_844"),
        ("english/2022_1_246_257_EN.pdf", "2022_1_246_257"),
        ("../../2022_1_2_3_EN.pdf", "2022_1_2_3"),  # only the basename is used; never unpacked
        ("2022_1_2_3_HIN.pdf", None),
        ("../../etc/passwd", None),
        ("2022_1_2_3_EN.pdf.exe", None),
        ("README", None),
    ],
)
def test_source_path_for(name: str, expected: str | None) -> None:
    assert source_path_for(name) == expected


def test_real_judgment_extracts_cleanly() -> None:
    result = extract_text(REAL_PDF)

    assert result.status == "ok"
    assert result.page_count == 5
    assert result.text is not None
    assert result.text.count("\f") == 4  # pages kept apart
    assert "\r" not in result.text
    assert result.char_count == len(result.text) > 5_000


def test_pdf_without_text_is_empty_not_ok() -> None:
    result = extract_text(blank_pdf(pages=3))

    assert (result.status, result.page_count, result.text) == ("empty", 3, None)


def test_corrupt_pdf_is_an_error() -> None:
    result = extract_text(b"%PDF-1.7 this is not really a pdf")

    assert result.status == "error"
    assert result.error is not None
    assert result.text is None


def test_archive_reader_skips_unexpected_members(tmp_path: Path) -> None:
    archive = make_tar(
        tmp_path / "english.tar",
        {
            "2022_17_840_844_EN.pdf": REAL_PDF,
            "2022_1_1_1_EN.pdf": b"pdf-bytes",
            "notes.txt": b"hello",
            "2022_1_1_1_HIN.pdf": b"regional",
        },
        with_dir=True,
    )
    stats = YearStats(year=2022)

    members = dict(iter_archive_pdfs(archive, stats))

    assert set(members) == {"2022_17_840_844", "2022_1_1_1"}
    assert members["2022_17_840_844"] == REAL_PDF
    assert (stats.pdfs_in_archive, stats.skipped_members) == (2, 3)


def test_archive_reader_skips_oversized_members(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(text_stage, "MAX_PDF_BYTES", 10)
    archive = make_tar(tmp_path / "english.tar", {"2022_1_1_1_EN.pdf": b"x" * 11})
    stats = YearStats(year=2022)

    assert list(iter_archive_pdfs(archive, stats)) == []
    assert stats.skipped_members == 1


def test_report_shows_rate_and_failures() -> None:
    stats = YearStats(year=2022, ok=9, empty=1, chars_per_page=[2000.0, 2200.0])
    stats.failures = [Failure("2022_1_1_1", "empty", "12 characters over 3 pages")]

    text = TextReport(run_id=4, years=[stats]).to_markdown()

    assert "run 4" in text
    assert "Clean extraction rate: 9/10 = 90.0%" in text
    assert "Median characters per page: 2,100" in text
    assert "- `2022_1_1_1`: empty, 12 characters over 3 pages" in text


def test_summary_is_json_friendly() -> None:
    stats = YearStats(year=2022, chars_per_page=[1.0, 3.0])

    summary = stats.summary()

    assert summary["median_chars_per_page"] == 2
    assert "chars_per_page" not in summary
