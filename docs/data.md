# The corpus

*Decided in #6, 19 November 2026. Numbers below come from `scripts/profile_corpus.py` (run it with `uv run poe profile-corpus`).*

## Source

**Indian Supreme Court Judgments** on the Registry of Open Data on AWS, managed by [Dattam Labs](https://dattam.in), licensed **CC-BY-4.0**.

- Registry: https://registry.opendata.aws/indian-supreme-court-judgments
- Documentation: https://github.com/vanga/indian-supreme-court-judgments/blob/main/opendata/docs/dataset.md
- Bucket: `s3://indian-supreme-court-judgments` (region `ap-south-1`), readable without AWS credentials
- Updated every two months, so Themis records which snapshot it ingested (see "Reproducibility")

Licence and attribution details are in [`DATA_LICENSE.md`](../DATA_LICENSE.md).

### Layout

| Path | Contents |
|---|---|
| `metadata/parquet/year=YYYY/metadata.parquet` | One row per judgment (structured metadata) |
| `data/tar/year=YYYY/english/english.tar` | All English PDFs for the year, in one archive |
| `data/tar/year=YYYY/english/english.index.json` | File list and count for that archive |
| `data/pdf/year=YYYY/english/<path>_EN.pdf` | The same PDFs, individually |

A metadata row's `path` (for example `2020_4_552_564`) names its PDF: `2020_4_552_564_EN.pdf`.

### Metadata fields

| Field | Example | Use in Themis |
|---|---|---|
| `title` | RAMNATH AGRAWAL & ORS. versus FOOD CORPORATION OF INDIA & ORS. | Case title in citations |
| `petitioner`, `respondent` | | Party search |
| `judge` | N.V. RAMANA | Bench filter |
| `citation` | [2020] 4 S.C.R. 552 | Report citation (present for 100% of rows) |
| `case_id` | 2020 INSC 395 | Neutral citation, present for 99.2% of judgments from 2015 on. **Not unique**: connected matters decided together share one (e.g. `2015 INSC 1041` covers three rows). Stored and indexed, but `path` is the key |
| `cnr` | ESCR010002942020 | Court's case number record |
| `decision_date` | 13-05-2020 (DD-MM-YYYY) | Date filters |
| `disposal_nature` | Dismissed, Appeal(s) allowed | Shown with results |
| `available_languages` | ENG,HIN,PUN | Confirms an English version exists |
| `path` | 2020_4_552_564 | Locates the PDF |
| `author_judge` | — | **Empty in every row; not used** |
| `description` | Issue for Consideration ... Headnotes ... | Official headnote, stored as `headnote`. **Only present from 2024** (162 of 782 that year), so it can help search but nothing may depend on it |
| `raw_html`, `scraped_at`, `nc_display`, `court` | | `scraped_at` is kept as provenance; the rest is stored raw (except `raw_html`) and not used in v1 |

## What the profile shows

**Size of the whole dataset:** 43,594 judgments (1950 to 2026), 43,588 with an English PDF. English archives total about **22.7 GB**.

**English judgments and archive size by year:**

| Year | Judgments | Archive (MB) | | Year | Judgments | Archive (MB) |
|---|---|---|---|---|---|---|
| 2010 | 907 | 603 | | 2018 | 795 | 323 |
| 2011 | 848 | 580 | | 2019 | 1,050 | 392 |
| 2012 | 623 | 465 | | 2020 | 571 | 253 |
| 2013 | 854 | 603 | | 2021 | 708 | 373 |
| 2014 | 795 | 527 | | 2022 | 1,017 | 451 |
| 2015 | 761 | 508 | | 2023 | 854 | 401 |
| 2016 | 589 | 387 | | 2024 | 782 | 203 |
| 2017 | 732 | 502 | | 2025 | 897 | 177 |
| | | | | 2026 | 261 (partial year) | 52 |

**What a judgment looks like** (12 PDFs sampled across 2022):

- Median **22 pages** and about **48,000 characters** of text.
- **Every sampled PDF has a text layer**, so no OCR is needed for this period.
- Judgments number their own paragraphs (`1.`, `2.`, ...). The median judgment has between **38** (counting only numbers that run in strict sequence) and **53** (counting every match) numbered paragraphs, so the estimates below use **about 45**: roughly 1,000 characters (about 250 tokens) each, a good size for retrieval and citation.
- A simple "number at the start of a line" pattern also picks up page numbers and report page references (one sample "reached" paragraph 421 in a 9-page judgment). The splitter in #9 must check that numbers run in sequence, not just match the pattern.

## Decision: v1 corpus is 2015 to 2024

| Option | Judgments | Download | Est. paragraphs | Notes |
|---|---|---|---|---|
| 2020–2024 | 3,932 | 1.7 GB | ~180,000 | Fastest to iterate, but only five years of law |
| **2015–2024** | **7,859** | **3.8 GB** | **~355,000** | **A full decade; fits comfortably on a laptop** |
| 2010–2024 | 11,886 | 6.6 GB | ~535,000 | More coverage, roughly 1.6× the cost of every run |

**v1 uses 2015 to 2024 inclusive**, for these reasons:

1. **A complete decade** of the Court's work, including landmark rulings such as *K.S. Puttaswamy v. Union of India* (24 August 2017) on privacy and its 2018 sequel on Aadhaar, *Navtej Singh Johar* (2018) and *Joseph Shine* (2018). All are confirmed present in the metadata. That's enough for meaningful questions from all three audiences.
2. **Complete years only.** 2025 is still being filled in by bi-monthly updates and 2026 is partial, so including them would make the corpus change under the evals.
3. **Laptop-sized.** About 3.8 GB to download, roughly 0.4 GB of extracted text, and around 355,000 paragraphs to embed.
4. **Older landmarks become useful test cases.** Questions that need, say, *Kesavananda Bharati* (1973) or *Maneka Gandhi* (1978) fall outside the corpus. They're good unanswerable questions for the abstention eval (#23), testing that Themis declines instead of answering from the model's memory.

**For development**, the pipeline runs on a single year (**2022**, 1,017 judgments, 451 MB) so iterations take minutes. The full decade is used for the eval runs and the published results.

The range is a setting (`THEMIS_CORPUS_YEAR_START`, `THEMIS_CORPUS_YEAR_END`), so widening it later is a config change and a re-run, not a code change.

### Estimates for 2015–2024

| | Estimate | Basis |
|---|---|---|
| Download | 3.8 GB | Sum of the English archives |
| Extracted text | ~0.4 GB | 7,859 × ~48,000 characters |
| Paragraphs | ~355,000 | 7,859 × ~45 |
| Vectors | ~0.5 GB (384-dim) to ~1.1 GB (768-dim), plus the HNSW index | Paragraphs × dimensions × 4 bytes |
| Text extraction | ~6–7 minutes | pypdfium2 at ~450 pages/s on ~173,000 pages (see ADR-0006) |
| Embedding on CPU | Roughly 30–90 minutes | Depends on the model chosen in #11; measured there |

These are estimates from a 12-PDF sample. Measured numbers are recorded below as each stage runs at full size.

### Measured: text extraction (#8)

| Year | Judgments | Clean (`ok`) | Empty | Errors | Pages | Median chars/page | Time (incl. 451 MB download) |
|---|---|---|---|---|---|---|---|
| 2022 | 1,017 | **1,017 (100%)** | 0 | 0 | 22,430 | 2,210 | 59 s |

A re-run downloads nothing and skips all 1,017 PDFs as unchanged (0.8 s). The full 2015–2024 run will be added here once it has run on a machine with enough free memory.

### Measured: paragraph splitting (#9)

| Year | Judgments | Paragraphs | Own numbering | No warnings | Time |
|---|---|---|---|---|---|
| 2022 | 1,017 | 39,139 (33,471 numbered, 550 unnumbered, 5,118 headnote parts) | 1,010 | **932 (91.6%)** | 24 s |

Numbered paragraphs average about 1,170 characters. How the splitter works, and its known limitations, are in [ADR-0007](adr/0007-paragraph-splitting.md).

### Measured: separate opinions (#49, splitter v2)

Re-splitting 2015-2024 with splitter v2 took 4 min 30 s. Paragraphs are rewritten only for judgments whose split changed, so the rest keep their ids. 2,854 of 7,855 judgments changed, most of them in 2015-2017, where margin letters glued to paragraph numbers ("B 62.") had hidden paragraph starts. Only 11 changed in 2022.

| | v1 | v2 |
|---|---|---|
| Court paragraphs (2015-2024) | 244,871 | 258,334 |
| Paragraphs over 2,000 words | 1,120 | 1,024 |
| Paragraphs over 10,000 words | 113 (95 judgments) | 66 (55 judgments) |
| Largest paragraph | 207,310 words (Aadhaar) | 86,884 words |
| Judgments with warnings, 2015 / 2016 / 2017 | 671 / 487 / 614 | 387 / 451 / 517 |
| Judgments with more than one opinion | (not detected) | 172 |

How opinions are found, and what's left, is in [ADR-0013](adr/0013-separate-opinions.md). Re-extracting references redid exactly the 2,854 changed judgments (2.8 min).

### Measured: no more giant paragraphs (#51, splitter v3)

The 55 judgments that still had a paragraph over 10,000 words after v2 had four kinds of cause (listed in #51). Two rules cover them:

- **A list that carries on the numbering.** In 2022 INSC 1075, para 14 lists exhibits numbered "15." to "44.", so the real paras 15 to 44 that follow looked like a quote, and the judgment's numbering never resumed: para 44 ran to 20,475 words. When a quote opens with the number right after one already accepted, the splitter now also tries the other reading (the list was the quote; this is the judgment resuming) and keeps it if it explains more paragraphs and reaches further into the text. 2022 INSC 1075 now splits into 145 parts, the longest (para 80) 1,010 words.
- **A safety net for the rest.** Tables of contents, appendices without an ANNEXURE heading, later opinions with numbering of their own, statute text in `(n)` numbering: no real paragraph runs past 10,000 words, so one that does keeps its text up to the next line that looks like any paragraph start (or its first part, if none comes soon), and the rest becomes unnumbered parts. Nothing is cited under a number it doesn't have; the warning `paragraph N ran to … words` records each cut. Size-based parts also break after 9,600 characters even without a sentence end, for tables that never have one.

Re-splitting 2015-2024 took 2 min 56 s and rewrote 148 judgments (25 in 2022); references for them were re-extracted and the changed 2022 texts re-embedded (5.4 min together).

| | v2 | v3 |
|---|---|---|
| Court paragraphs (2015-2024) | 258,334 | 263,910 |
| Paragraphs over 2,000 words | 1,024 | 917 |
| Paragraphs over 10,000 words | 66 (55 judgments) | **0** |
| Largest paragraph | 86,884 words | 9,942 words |

What's left: 917 paragraphs over 2,000 words, most of them genuinely long (quoted statutes and earlier judgments). Later opinions with numbering of their own that doesn't restart at 1 (e.g. the partial concurrences in 2024 INSC 812 and 835) are now unnumbered parts rather than one giant paragraph, but are still not named as separate opinions.

**Eval labels.** Labels are keyed by judgment, paragraph position and text hash, so re-splitting made 15 of them stale. 13 were grade 0 (not relevant) on old giant paragraphs and were dropped (an unjudged paragraph also counts as 0). The other 2 were t20's grade-2 labels on 2022 INSC 1212 "paras 17 and 18", which were really K.K. Ahuja's paragraphs quoted inside the judgment's para 16. They now point at para 16, in both the retrieval labels and the answer set.

### Measured: reference extraction (#10)

2022, extractor v1: 1,017 judgments in 49 s; a re-run skips all of them (2.4 s).

| Court paragraphs | With a reference | Provisions | Case citations | Linked to a corpus judgment |
|---|---|---|---|---|
| 34,021 | 13,999 (41%) | 45,232 | 9,387 | 27 (only SCR/INSC citations can link) |

How each provision's statute was found: named 24.7%, defined through the judgment's shorthand 19.7%, inherited from a chain 1.9%, defaulted (Article → Constitution, Order/Rule → CPC) 9.8%, inferred from the judgment's dominant statute 23.2%, unresolved 20.7%. Most cited (excluding inferred): Constitution 7,038, IPC 3,669, CrPC 2,078, CPC 1,269, Arbitration and Conciliation Act 859, IBC 703.

**Precision, checked by hand.** References were reviewed in two random samples of 50 paragraphs that contain at least one reference: a development sample the rules were tuned on, then a held-out sample drawn and reviewed before any further change. Held-out results:

| Statute found by | Correct |
|---|---|
| Named | 40/42 (95%) |
| Defined | 27/27 (100%) |
| Inherited | 1/1 |
| **Explicit (the three above)** | **68/70 (97%)** |
| Default | 19/21 (90%) |
| Inferred | 17/23 (74%) |
| **All with a statute** | **104/114 (91%)** |
| Case citations | 37/37 (100%) |

Every one of the 130 provisions in the held-out sample was a real provision. Because inference is clearly less precise, statute filters leave inferred references out by default. The review exposed six bugs that were then fixed (and pinned with unit tests): "Act of 1981" misparsed, a phrase ending in "constitution" taken as the Constitution, "to" not linking a chain, "the Code" inferred as the IPC, bare articles defaulted to the Constitution when the judgment cites the same article of a schedule, and a list of Acts turned into one id. On the held-out sample they remove 7 of the 10 errors; that figure is not independent, so 91% is the number reported. Both reviewed samples, with a verdict and reason for every reference, are in [`evals/references/review-2022.jsonl`](../evals/references/review-2022.jsonl); `uv run python scripts/reference_precision.py` recomputes these tables.

### Measured: the full 2015-2024 corpus (#12, #13)

`themis ingest --years 2015-2024 --skip embeddings` with one archive downloaded at a time, on top of the already-loaded 2022: 38 min in total.

| Stage | Time | Result |
|---|---|---|
| metadata | 18.5 s | 7,861 rows, all unchanged |
| text | 27 min 32 s | 6,839 judgments extracted, 0 errors; 2 listed in 2023 metadata have no PDF in the archive (`2023_10_160_288`, `2023_3_30_compressed`) |
| paragraphs | 4 min 30 s | 247,533 new paragraphs (286,672 in all; 244,871 are the court's own) |
| references | 5 min 48 s | 291,427 provisions and 56,522 citations; 1,327 citations linked to judgments in the corpus |

The decade's references resolve much as 2022's did: named 22.8%, defined 17.2%, inherited 1.7%, default 11.3%, inferred 23.7%, unresolved 23.4%. Embeddings for the other nine years are not done yet (about 15 hours on a laptop CPU).

**Full-text search latency** (`uv run poe bench-search`): 50 queries from `evals/search-latency-queries.txt` (natural-language questions, section numbers, phrases, year/judge/statute filters), each run 5 times after a warm-up, 20 results each, over the 244,871 court paragraphs:

| | p50 | p95 | max |
|---|---|---|---|
| 2022 only (34,021 paragraphs) | 6.2 ms | 16.7 ms | 22.5 ms |
| 2015-2024 (244,871 paragraphs) | 6.5 ms | **20.6 ms** | 40.9 ms |

Seven times the data cost almost nothing at the median, because most queries are answered at the strictest match level (ADR-0010). Two fixes were needed to get there: running `ANALYZE` after bulk loads, and building each search's plan for its own values (a reused generic plan made one judge-filtered query 280-400 ms). The GIN index is 78 MB.

**Vector and hybrid search latency** (#14, `uv run poe bench-search --strategy vector|hybrid`): same 50 queries, same method, re-measured for all three on 22 Nov 2026. Vectors cover 2022 only (39,903 vectors), full-text covers the decade:

| Strategy | p50 | p95 | max |
|---|---|---|---|
| fulltext | 6.3 ms | 17.1 ms | 32.4 ms |
| vector (includes embedding the query on CPU) | 21.7 ms | 44.9 ms | 94.8 ms |
| hybrid (both at depth 50, fused) | 44.2 ms | 86.2 ms | 234.5 ms |
| hybrid-rerank (#15, MiniLM-L-6 on CPU, 1.5 s budget; 2 runs per query) | 1,354 ms | 1,522 ms | 1,818 ms |

Reranking dominates its strategy's time; the budget (ADR-0012) keeps p95 at about 1.5 s. Oversized paragraphs (with splitter v1, 1,120 over 2,000 words and 113 over 10,000; see #49) are cut before the reranker tokenizes them. The slowest vector query is judge-filtered (95 ms): a selective filter makes the HNSW iterative scan walk further. Until the other years are embedded, vector hits come only from 2022, and hybrid hits in other years come only from full-text (ADR-0011).

### Measured: embeddings (#11)

`bge-small-en-v1.5` on CPU (AMD Ryzen 5 7520U, 4 cores / 8 threads, Docker with 8 GB), batch size 16:

| Year | Court paragraphs | Distinct texts | Cut into windows | Vectors | Tokens | Time | Throughput | Table | HNSW index |
|---|---|---|---|---|---|---|---|---|---|
| 2022 | 34,021 | 33,612 | 3,017 (9.0%) | 39,903 | 9.85 M | 97 min | **5.8 texts/s** (~1,700 tokens/s) | 162 MB | 78 MB |

A re-run embeds nothing (33,612 already embedded). Sorting each chunk by length before batching raised throughput from 3.5 to 5.8 texts/s (1.7x) against batching in database order. At this rate the full 2015-2024 corpus (~300k distinct texts) takes about 15 hours; the run is resumable, so it can be done in several sittings. Design and alternatives: [ADR-0008](adr/0008-paragraph-embeddings.md).

## Reproducibility

The dataset is updated every two months, so ingestion (#7, #8) records for each run:

- the S3 `ETag` and size of every archive and metadata file it read
- the `scraped_at` value of every metadata row
- the run date and year range

That's enough to tell whether a later run saw different data, and to explain any change in eval results.

## Known data quirks

- `author_judge` is always empty, so authorship can't come from metadata.
- `decision_date` is a `DD-MM-YYYY` string; ingestion parses it into a real date.
- **Some judgments are listed in two yearly files**: the year they were decided and the year their law report appeared. In 2015–2024 there are three (`2016_9_771_799`, `2017_5_160_276`, `2019_10_133_142`); for example *Salam Samarjeet Singh* was decided in October 2015, reported in [2016] 9 SCR, and appears in both the 2015 and 2016 files. Both copies carry the same `year` field (the report year) and differ only in `scraped_at`. Ingestion keys on `path` and takes `year` from the row, not the file, so the second copy is recognised as unchanged. The full 2015–2024 load therefore reads 7,861 rows and stores **7,858 judgments**.
- `year` is the law-report year, which can be a year after the decision. Date filters use `decision_date`, not `year`.
- About 1,220 rows across all years have an empty `available_languages`, but the English archive still contains a PDF for nearly every judgment (43,588 of 43,594), so Themis trusts the archive, not this field.
