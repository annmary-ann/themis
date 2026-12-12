# Development

How to work on Themis: setup, the local stack, building the corpus from scratch, the CLI, the API, evals and tracing. To just try it, see [Try it](../README.md#try-it).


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

## Local stack

Requires Docker. Postgres (with pgvector) listens on host port **5433**, so it can run beside another Postgres on 5432. Jaeger's UI is at http://localhost:16686. Every port is published on 127.0.0.1 only, so nothing on your network can reach the database (its password is the default `themis`), the traces or the API.

```bash
uv run poe up                 # start Postgres + Jaeger, then apply migrations
uv run poe test-integration   # database tests, run inside a Linux container
uv run poe typecheck-docker   # mypy inside Linux
uv run poe down               # stop the stack (data is kept)
```

The Docker-based tasks also work on Windows machines where Smart App Control blocks native Python extensions.

## Building the corpus

```bash
uv run poe ingest --years 2022                     # every stage for one year (development corpus)
uv run poe ingest --years 2022 --skip embeddings   # the same without the slow step (~3 min)
uv run poe ingest                                  # the full corpus, 2015-2024
uv run poe ingest text --years 2022                # one stage on its own
```

One command runs every stage in order: metadata → text (downloads ~3.8 GB for the decade once, cached in a Docker volume) → paragraphs → references → embeddings. Each run writes `reports/ingest-<date>.md`, with status, time, counts and failures per stage followed by each stage's detailed report, and logs every stage and year as it goes (`THEMIS_LOG_FORMAT=json` for one JSON object per line). If a stage fails, the later ones are skipped and the command exits non-zero.

Every stage is idempotent: a re-run writes only what changed (text extraction skips any PDF whose hash and extractor version are unchanged; embeddings skip texts already embedded), so after a failure you just run it again. Every run records which source files and ETags it read. See [`docs/data.md`](data.md) for the corpus, its quirks and measured timings.

## Language model

Answers (M3) go through one interface, chosen with `THEMIS_LLM_PROVIDER` (ADR-0003):

- **`local`** (default): [Ollama](https://ollama.com) on this machine, e.g. `ollama pull qwen2.5:3b`. Nothing leaves the machine and calls cost nothing.
- **`hosted`**: any OpenAI-compatible chat API, with your own URL, key and prices (`THEMIS_HOSTED_URL`, `THEMIS_HOSTED_API_KEY`, `THEMIS_HOSTED_PRICE_IN`/`_OUT`). Most hosted vendors offer one, and so do vLLM, llama.cpp's server, LM Studio and Ollama (at `/v1`). Your questions and the retrieved paragraphs go to whoever runs that URL.
- **`fake`**: scripted replies, for tests and for running without a model.

Ask a question (the agent, #18): it classifies the question, writes search queries, retrieves and grades paragraphs (retrying once with new queries if too little is relevant), then drafts an answer that cites them. The citation verifier (#19, [ADR-0004](adr/0004-citation-verification-gate.md)) then checks every sentence. A citation to a source the draft wasn't given is removed. A local NLI model scores whether each cited paragraph supports its sentence, and the LLM judges only the uncertain middle. Unsupported sentences are removed whole, and if none is left, Themis declines:

```bash
uv run poe cli ask 'Can an undertrial get bail after years in jail?' --audience student
```

The agent needs `langgraph`, which some locked-down Windows machines can't load (a blocked DLL). There, `uv run poe test-docker` runs the unit tests in Linux, as CI does.

Every call is logged to the `llm_calls` table with its purpose, tokens, cost and latency. `THEMIS_LLM_CACHE=read-write` reuses earlier replies. `replay` never calls a model, which is what CI uses.

## Traces

`uv run poe up` starts Jaeger next to Postgres. `uv run poe api` (or `poe preview-page`) sends a trace for every request, and http://localhost:16686 shows it: the request, each agent step, every search, model call, citation check and SQL statement, with their counts and timings. Outside compose, set `OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318`. Questions and answers are never recorded, only their lengths.

## Demo page

`uv run poe api`, then open http://localhost:8000. Type a question and pick who the answer is for. You see each step as it finishes, then the verified answer. Click any citation to read the paragraph it points to. The page is plain HTML, CSS and JavaScript served by the API (`src/themis/api/static`), with no build step and a strict Content-Security-Policy.

`uv run poe preview-page` serves the same page without a language model: search and the citation verifier are real, but the "answer" just quotes the top paragraphs. It is for checking the page, not for demos.

## API

```bash
uv run poe api        # http://localhost:8000/docs (needs `poe up` and an ingested corpus)
curl -N -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "Can an undertrial get bail after years in jail?", "audience": "student"}'
curl 'localhost:8000/search?q=anticipatory%20bail&statute=crpc&section=438&year_from=2018'
```

`POST /ask` streams server-sent events: a `status` event as each agent step finishes, then `answer`, `citations` and a `final` event that holds everything. The draft itself is never streamed, because nothing reaches the reader before the citation verifier has checked it ([ADR-0014](adr/0014-stream-progress-not-drafts.md)). Every citation links to `/paragraphs/{id}`. `/judgments/{id}` and `/judgments/{id}/paragraphs/{n}` open judgments and numbered paragraphs. `/readyz` returns 503 until the database and the language model can both be reached.

Set `THEMIS_API_KEYS` to require a key (`Authorization: Bearer <key>` or `X-API-Key`). It is required in production; with no keys set, the API is open for local development and logs a warning. Each caller is rate limited: 6 answers and 120 other requests per minute by default, with `429` and `Retry-After` beyond that. Errors are `application/problem+json` with a stable `code` and a `request_id`, which is also sent in the `X-Request-ID` header and written to the access log.

## Searching

```bash
uv run poe cli search 'bail for an undertrial held for years without trial'
uv run poe cli search '"anticipatory bail" custodial interrogation' --years 2018-2024
uv run poe cli search 'quashing FIR settlement' --statute crpc --section 482 --judge "INDIRA BANERJEE"
uv run poe cli search 'can the police arrest someone without a warrant' --strategy vector
```

Four strategies, all with the same filters:

- `--strategy hybrid-rerank` (the default) runs full-text and vector search, merges them by reciprocal rank fusion, and has a local cross-encoder reread the top 20 and reorder them, within a latency budget (`THEMIS_RERANK_BUDGET_MS`, default 1.5 s; see [ADR-0012](adr/0012-cross-encoder-reranking.md)).
- `--strategy vector` finds paraphrases with the embedding model. It is nearly as good and about 30x faster, but only covers years that have been embedded.
- `--strategy hybrid` is the same fusion without reranking.
- `--strategy fulltext`: quoted phrases must appear as written, and a paragraph must contain all of a query's other terms, relaxing to at least half when that finds too little.

`uv run poe bench-search [--strategy vector|hybrid|hybrid-rerank]` measures latency over the loaded corpus. p95 over 2015-2024: full-text 17 ms, vector 45 ms, hybrid 86 ms, hybrid-rerank 1.52 s (laptop CPU).

`uv run poe test-integration` uses a separate `themis_test` database, so it never touches the data you've loaded.

## Evaluating answers

```bash
uv run poe eval-answers run --sample 20   # a stratified subset; drop --sample for all 100
uv run poe eval-answers report <run-id>   # re-score a saved run
```

This scores the agent against the 100-question answer set ([docs/evals.md](evals.md)). Measured: whether it answers or declines correctly, key points covered, citation precision and recall against gold paragraphs, groundedness, latency and cost. Every metric is computed for the raw draft and for the verified answer, which shows what the citation verifier changes. Runs resume where they stopped.

Current numbers for search and answers are in the [README](../README.md#results); every run, with its method and caveats, is in [results.md](results.md).

## Load testing

`uv run poe load-test` runs [k6](https://k6.io) from its Docker image against the API: [`loadtest/README.md`](../loadtest/README.md).

## The demo snapshot

`docker compose --profile demo up` downloads a `pg_dump` of the corpus database from a GitHub release, checks its SHA-256 and restores it into an empty database before migrations run (#90). To make a new one after changing the corpus:

```bash
uv run poe snapshot          # snapshot/themis-corpus-v1.dump and its SHA-256
```

Attach it to a new release (`gh release create snapshot-v2 snapshot/... --prerelease`), then update `THEMIS_SNAPSHOT_URL` and `THEMIS_SNAPSHOT_SHA256` in `compose.yaml`. Cached model calls (`llm_calls`) are left out of the dump.

## Recording the demo GIF

`docs/img/demo.gif` is a real run, recorded by a script so it can be redone after any change to the page (#22). A headless Chrome types the question, asks, waits for the verified answer, scrolls to it and opens the first citation, taking a screenshot every 150 ms (every 2 s while it waits). The GIF keeps every frame except the wait, which is cut to a few frames and labelled with its real length.

```bash
docker compose --profile demo up                 # with Ollama running and qwen2.5:3b pulled
cd scripts/demo-gif && npm i playwright@1         # drives the installed Chrome; nothing else is downloaded
node record.js "Can an electricity regulator revise a tariff it already fixed for a past period during a truing-up exercise?" practitioner
uv run --with pillow python build_gif.py ../../docs/img/demo.gif
```

Answers vary from run to run. Ask one question first so the models are loaded, check the answer `record.js` prints, and record again if it's a poor example. The current GIF is 1.1 MB at 960 px wide.

## Trace picture

The trace in the README is drawn from a real `/ask` request by `scripts/trace_svg.py`, which reads Jaeger's API: `uv run python scripts/trace_svg.py --out docs/img/ask-trace.svg` while Jaeger has the trace.
