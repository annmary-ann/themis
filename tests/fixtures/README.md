# Test fixtures

- `metadata_2024_sample.parquet`: eight real metadata rows from the 2024 file, with `raw_html` shortened and a few rows edited to cover edge cases (missing neutral citation, impossible date, messy whitespace, older duplicate, missing path).
- `2022_17_840_844_EN.pdf`: one real 5-page Supreme Court judgment, used to test text extraction.
- `judgments/*.txt.gz`: the extracted text of ten real 2022 judgments, chosen to cover every paragraph-numbering pattern (quoted numbering, headnote holdings, `1.0`/`2.1` and `2a` sub-paragraphs, `(1)` style, unnumbered openings and orders). Their expected splits were checked by hand; see `tests/ingest/test_paragraphs.py`.

Both come from the **Indian Supreme Court Judgments** dataset by [Dattam Labs](https://dattam.in), licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/), via https://registry.opendata.aws/indian-supreme-court-judgments. See [`DATA_LICENSE.md`](../../DATA_LICENSE.md).
