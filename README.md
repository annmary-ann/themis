# Themis

[![CI](https://github.com/annmary-ann/themis/actions/workflows/ci.yml/badge.svg)](https://github.com/annmary-ann/themis/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**A legal research agent over Indian Supreme Court judgments that never fabricates a citation.**

Themis answers legal research questions from the text of Supreme Court judgments. Every claim in an answer cites a specific paragraph, and a verification step removes any claim its cited paragraph doesn't support. When nothing supported is left, Themis says so instead of guessing.

> 🚧 **In active development.** v1.0 is planned for 18 December 2026. Progress is tracked on the [project board](https://github.com/users/annmary-ann/projects/6).

## Planned architecture

Full design: [`docs/architecture.md`](docs/architecture.md). Key decisions are recorded as [ADRs](docs/adr/).

- **Audiences:** answers tailored for the general public, law students or junior advocates, with the same citation checks for all three
- **Models:** a hosted API model or a local model, switched by one setting
- **Data:** Supreme Court judgments (AWS Open Data, CC-BY-4.0), split into numbered, citable paragraphs
- **Retrieval:** hybrid full-text and vector search in Postgres with pgvector, plus a reranker
- **Agent:** LangGraph pipeline that drafts answers with inline citations and verifies every one
- **API:** FastAPI with streaming answers
- **Quality:** evaluation sets for retrieval and answers, gated in CI
- **Observability:** OpenTelemetry tracing for every request, retrieval call and model call

## License

Code: [Apache-2.0](LICENSE). Data: CC-BY-4.0, from the Indian Supreme Court judgments dataset on AWS Open Data.

Themis is a research tool, not legal advice.

## Development

Requires [uv](https://docs.astral.sh/uv/); it installs Python 3.12 for you.

```bash
uv sync                 # create the environment and install dependencies
uv run poe lint         # ruff lint and format check
uv run poe test         # pytest with coverage
uv run poe typecheck    # mypy --strict
uv run poe hooks        # install the pre-commit hooks
cp .env.example .env    # optional: local settings
```

`uv run poe check` runs everything CI runs.

### Local stack

Requires Docker. Postgres (with pgvector) listens on host port **5433**, so it can run beside another Postgres on 5432. Jaeger's UI is at http://localhost:16686.

```bash
uv run poe up                 # start Postgres + Jaeger, then apply migrations
uv run poe test-integration   # database tests, run inside a Linux container
uv run poe typecheck-docker   # mypy inside Linux
uv run poe down               # stop the stack (data is kept)
```

The Docker-based tasks also work on Windows machines where Smart App Control blocks native Python extensions.

### Building the corpus

```bash
uv run poe cli ingest metadata --years 2022   # 1. metadata for one year, for development (~4 s)
uv run poe cli ingest text --years 2022       # 2. download that year's PDFs and extract text (~1 min)
uv run poe cli ingest paragraphs --years 2022 # 3. split into citable paragraphs (~25 s)

uv run poe cli ingest metadata                # the full corpus, 2015-2024
uv run poe cli ingest text                    # downloads ~3.8 GB once, cached in a Docker volume
uv run poe cli ingest paragraphs
```

Each stage is idempotent: a re-run writes only what changed (text extraction skips any PDF whose hash and extractor version are unchanged), and every run records which source files and ETags it read. See [`docs/data.md`](docs/data.md) for the corpus and its quirks.

`uv run poe test-integration` uses a separate `themis_test` database, so it never touches the data you've loaded.
