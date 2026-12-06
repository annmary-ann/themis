# Themis

[![CI](https://github.com/annmary-ann/themis/actions/workflows/ci.yml/badge.svg)](https://github.com/annmary-ann/themis/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

**A legal research agent over Indian Supreme Court judgments that never fabricates a citation.**

Themis answers legal research questions from the text of Supreme Court judgments. Every claim in an answer cites a specific paragraph, and a verification step removes any claim its cited paragraph doesn't support. When nothing supported is left, Themis says so instead of guessing.

> 🚧 **In active development.** v1.0 is planned for 18 December 2026. Progress is tracked on the [project board](https://github.com/users/annmary-ann/projects/6).

## Try it

Everything runs on your machine, free: no API key, no account, and nothing leaves the laptop. You need [Docker](https://docs.docker.com/get-docker/) and [Ollama](https://ollama.com/download), about 8 GB of free RAM and 6 GB of disk.

```bash
ollama pull qwen2.5:3b                     # the default local model (1.9 GB)
git clone https://github.com/annmary-ann/themis && cd themis
docker compose --profile demo up           # first run: downloads a 330 MB corpus snapshot and loads it (~5 min)
```

Then open http://localhost:8000 and ask a question. With the 3B model on a laptop CPU an answer takes 1 to 5 minutes; the page shows each step as it works. Traces of every request are at http://localhost:16686.

- The snapshot holds the 2015-2024 Supreme Court judgments (7,858 judgments split into numbered paragraphs, with statute and case references) and vector embeddings for 2022. It loads only into an empty database, so later runs start in seconds.
- **Linux:** Ollama listens on 127.0.0.1 by default, which containers can't reach. Start it with `OLLAMA_HOST=0.0.0.0 ollama serve`.
- **Another model:** pull it, then `THEMIS_LLM_MODEL=qwen3:4b docker compose --profile demo up`. Any OpenAI-compatible server works too (see [Language model](#language-model)).
- Stop with `Ctrl+C`. `docker compose --profile demo down -v` removes everything, including the database.

## Planned architecture

Full design: [`docs/architecture.md`](docs/architecture.md). Key decisions are recorded as [ADRs](docs/adr/).

- **Audiences:** answers tailored for the general public, law students or junior advocates, with the same citation checks for all three
- **Models:** a hosted API model or a local model, switched by one setting
- **Data:** Supreme Court judgments (AWS Open Data, CC-BY-4.0), split into numbered, citable paragraphs
- **Retrieval:** hybrid full-text and vector search in Postgres with pgvector, plus a reranker
- **Agent:** LangGraph pipeline that drafts answers with inline citations and verifies every one
- **API:** FastAPI with streaming answers
- **Quality:** evaluation sets for retrieval and answers ([docs/evals.md](docs/evals.md)), gated in CI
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
uv run poe ingest --years 2022                     # every stage for one year (development corpus)
uv run poe ingest --years 2022 --skip embeddings   # the same without the slow step (~3 min)
uv run poe ingest                                  # the full corpus, 2015-2024
uv run poe ingest text --years 2022                # one stage on its own
```

One command runs every stage in order: metadata → text (downloads ~3.8 GB for the decade once, cached in a Docker volume) → paragraphs → references → embeddings. Each run writes `reports/ingest-<date>.md`, with status, time, counts and failures per stage followed by each stage's detailed report, and logs every stage and year as it goes (`THEMIS_LOG_FORMAT=json` for one JSON object per line). If a stage fails, the later ones are skipped and the command exits non-zero.

Every stage is idempotent: a re-run writes only what changed (text extraction skips any PDF whose hash and extractor version are unchanged; embeddings skip texts already embedded), so after a failure you just run it again. Every run records which source files and ETags it read. See [`docs/data.md`](docs/data.md) for the corpus, its quirks and measured timings.

### Language model

Answers (M3) go through one interface, chosen with `THEMIS_LLM_PROVIDER` (ADR-0003):

- **`local`** (default): [Ollama](https://ollama.com) on this machine, e.g. `ollama pull qwen2.5:3b`. Nothing leaves the machine and calls cost nothing.
- **`hosted`**: any OpenAI-compatible chat API, with your own URL, key and prices (`THEMIS_HOSTED_URL`, `THEMIS_HOSTED_API_KEY`, `THEMIS_HOSTED_PRICE_IN`/`_OUT`). Most hosted vendors offer one, and so do vLLM, llama.cpp's server, LM Studio and Ollama (at `/v1`). Your questions and the retrieved paragraphs go to whoever runs that URL.
- **`fake`**: scripted replies, for tests and for running without a model.

Ask a question (the agent, #18): it classifies the question, writes search queries, retrieves and grades paragraphs (retrying once with new queries if too little is relevant), then drafts an answer that cites them. The citation verifier (#19, [ADR-0004](docs/adr/0004-citation-verification-gate.md)) then checks every sentence. A citation to a source the draft wasn't given is removed. A local NLI model scores whether each cited paragraph supports its sentence, and the LLM judges only the uncertain middle. Unsupported sentences are removed whole, and if none is left, Themis declines:

```bash
uv run poe cli ask 'Can an undertrial get bail after years in jail?' --audience student
```

The agent needs `langgraph`, which some locked-down Windows machines can't load (a blocked DLL). There, `uv run poe test-docker` runs the unit tests in Linux, as CI does.

Every call is logged to the `llm_calls` table with its purpose, tokens, cost and latency. `THEMIS_LLM_CACHE=read-write` reuses earlier replies. `replay` never calls a model, which is what CI uses.

### Traces

`uv run poe up` starts Jaeger next to Postgres. `uv run poe api` (or `poe preview-page`) sends a trace for every request, and http://localhost:16686 shows it: the request, each agent step, every search, model call, citation check and SQL statement, with their counts and timings. Outside compose, set `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`. Questions and answers are never recorded, only their lengths.

### Demo page

`uv run poe api`, then open http://localhost:8000. Type a question and pick who the answer is for. You see each step as it finishes, then the verified answer. Click any citation to read the paragraph it points to. The page is plain HTML, CSS and JavaScript served by the API (`src/themis/api/static`), with no build step and a strict Content-Security-Policy.

`uv run poe preview-page` serves the same page without a language model: search and the citation verifier are real, but the "answer" just quotes the top paragraphs. It is for checking the page, not for demos.

### API

```bash
uv run poe api        # http://localhost:8000/docs (needs `poe up` and an ingested corpus)
curl -N -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Can an undertrial get bail after years in jail?", "audience": "student"}'
curl 'localhost:8000/search?q=anticipatory%20bail&statute=crpc&section=438&year_from=2018'
```

`POST /ask` streams server-sent events: a `status` event as each agent step finishes, then `answer`, `citations` and a `final` event that holds everything. The draft itself is never streamed, because nothing reaches the reader before the citation verifier has checked it ([ADR-0014](docs/adr/0014-stream-progress-not-drafts.md)). Every citation links to `/paragraphs/{id}`. `/judgments/{id}` and `/judgments/{id}/paragraphs/{n}` open judgments and numbered paragraphs. `/readyz` returns 503 until the database and the language model can both be reached.

Set `THEMIS_API_KEYS` to require a key (`Authorization: Bearer <key>` or `X-API-Key`). It is required in production; with no keys set, the API is open for local development and logs a warning. Each caller is rate limited: 6 answers and 120 other requests per minute by default, with `429` and `Retry-After` beyond that. Errors are `application/problem+json` with a stable `code` and a `request_id`, which is also sent in the `X-Request-ID` header and written to the access log.

### Searching

```bash
uv run poe cli search 'bail for an undertrial held for years without trial'
uv run poe cli search '"anticipatory bail" custodial interrogation' --years 2018-2024
uv run poe cli search 'quashing FIR settlement' --statute crpc --section 482 --judge "INDIRA BANERJEE"
uv run poe cli search 'can the police arrest someone without a warrant' --strategy vector
```

Four strategies, all with the same filters:

- `--strategy hybrid-rerank` (the default) runs full-text and vector search, merges them by reciprocal rank fusion, and has a local cross-encoder reread the top 20 and reorder them, within a latency budget (`THEMIS_RERANK_BUDGET_MS`, default 1.5 s; see [ADR-0012](docs/adr/0012-cross-encoder-reranking.md)).
- `--strategy vector` finds paraphrases with the embedding model. It is nearly as good and about 30x faster, but only covers years that have been embedded.
- `--strategy hybrid` is the same fusion without reranking.
- `--strategy fulltext`: quoted phrases must appear as written, and a paragraph must contain all of a query's other terms, relaxing to at least half when that finds too little.

**How they compare** (retrieval eval, #16: 50 questions over 2022, grades drafted by Claude and not yet reviewed by a person; details and caveats in [docs/results.md](docs/results.md)):

| Strategy | Recall@10 | Recall@20 | MRR | nDCG@10 | p50 |
|---|---|---|---|---|---|
| fulltext | 0.319 | 0.512 | 0.629 | 0.365 | 287 ms |
| vector | 0.588 | 0.766 | 0.953 | 0.713 | 43 ms |
| hybrid | 0.545 | 0.803 | 0.899 | 0.661 | 382 ms |
| **hybrid-rerank** | 0.580 | 0.804 | 0.957 | 0.729 | 1.39 s |

`uv run poe bench-search [--strategy vector|hybrid|hybrid-rerank]` measures latency over the loaded corpus. p95 over 2015-2024: full-text 17 ms, vector 45 ms, hybrid 86 ms, hybrid-rerank 1.52 s (laptop CPU).

`uv run poe test-integration` uses a separate `themis_test` database, so it never touches the data you've loaded.

### Evaluating answers

```bash
uv run poe eval-answers run --sample 20   # a stratified subset; drop --sample for all 100
uv run poe eval-answers report <run-id>   # re-score a saved run
```

This scores the agent against the 100-question answer set ([docs/evals.md](docs/evals.md)). Measured: whether it answers or declines correctly, key points covered, citation precision and recall against gold paragraphs, groundedness, latency and cost. Every metric is computed for the raw draft and for the verified answer, which shows what the citation verifier changes. Runs resume where they stopped.

**Answer quality** (20 questions, local qwen2.5:3b on a laptop CPU; final answers after the verifier; details and caveats in [docs/results.md](docs/results.md)):

| | Baseline (25 Nov) | After #72 (27 Nov) | + #74 (replayed) | + #77 (2 Dec) |
|---|---|---|---|---|
| Answerable questions with a real answer | 47% | 76% | 76% | 76% |
| Out-of-scope / not-in-corpus questions declined | 100% | 67% | 100% | 67% |
| Key points covered | 10% | 14% | | 25% |
| Citation precision, same judgment as gold | 81% | 73% | | 81% |
| Citation recall vs gold paragraphs | 27% | 38% | | 38% |
| Latency p50 | 283 s | 257 s | | 215 s |

"Real answer" leaves out answers whose kept text didn't address the question: a heading with a label, or one stray sentence. The eval first counted those as answered, and #74 now declines them. No unsupported sentence reached the reader in any run. In the baseline, every wrong decline was a draft the verifier couldn't use: the small model cited nothing, or cited a source by its heading instead of its label. #72 maps headings to labels and asks once more when a paragraph is uncited. #74 stops empty headings from passing as claims, and declines when the little that survives doesn't answer the question. #77 lets the grader also consider the paragraphs either side of the best hits, in source slots left free. A small gain in gold paragraphs seen (23 → 24 of 60), within the run-to-run noise of n = 20. The one not-in-corpus slip (u08: an answer about consumer forums to a question about the Telecommunications Act) is now declined by #79: if the question names a statute, a cited judgment must mention it.
