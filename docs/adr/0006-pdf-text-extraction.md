# ADR-0006: Extract judgment text with pypdfium2, reading the yearly archives directly

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Every judgment arrives as a PDF. Paragraph splitting (#9), retrieval and citation all depend on getting clean text out of roughly 7,900 PDFs (about 173,000 pages) for 2015–2024. Profiling in #6 showed every sampled PDF has a text layer, so OCR isn't needed for this period.

Two choices: which PDF library, and whether to download individual PDFs or the dataset's yearly archives.

### Library

On the 12 sample judgments from 2022:

| Library | Licence | Pages | Characters | Numbered lines | Speed |
|---|---|---|---|---|---|
| PyMuPDF | **AGPL-3.0** (or commercial) | 353 | 777,531 | 607 | 349 pages/s |
| **pypdfium2** (PDFium) | **Apache-2.0 / BSD-3** | 353 | 792,896 | 606 | **444 pages/s** |

Both extract essentially the same text. PyMuPDF's AGPL licence would put copyleft obligations on anyone who distributes the Themis image, which conflicts with Themis being Apache-2.0. pdfminer.six (MIT) was ruled out as much slower.

### Download

The dataset offers each PDF individually or one `english.tar` per year, and its maintainers ask bulk users to prefer the archives.

## Decision

- Use **pypdfium2** for text extraction. PyMuPDF stays only in the developer-run profiling script (`scripts/profile_corpus.py`), which isn't part of the package or image.
- Download **one archive per year**, concurrently across years, into a local cache (`$THEMIS_DATA_DIR/archives/`). Skip the download when the cached file's ETag and size still match the source.
- **Read PDFs straight out of the archive in memory.** Nothing is unpacked to disk, so a malicious member name can't write outside the cache. Members are accepted only if they are regular files named like `YYYY_..._EN.pdf` and are under a size cap.
- Store each judgment's text with its **PDF's SHA-256 and the extractor version**. A re-run skips any PDF whose hash and extractor are unchanged, so re-extraction happens only when the source or the library changes.
- Keep page boundaries (pages joined with a form feed), so later stages can report page numbers.
- A PDF with almost no text is recorded as `empty`, and one that fails to parse as `error`. Both are counted and listed in the run report, never silently dropped.

## Consequences

- The whole stack stays under permissive licences.
- The first run for the decade downloads about 3.8 GB; later runs download nothing unless the dataset changed.
- Extraction is single-process at roughly 450 pages/s: about a minute for one year and a few minutes for the decade. That's fast enough not to need parallel extraction yet.
- Law-report PDFs include margin line letters (A–H) and running page numbers in the text. Cleaning those is #9's job; this stage stores the text as extracted.
