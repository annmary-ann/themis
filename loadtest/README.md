# Load test (#27)

[k6](https://k6.io) (open source, run from its Docker image) against a running API. Results and what they mean are in [`docs/results.md`](../docs/results.md#load-test-27).

```bash
# /search: serve the API, then
uv run poe up && uv run poe api        # http://localhost:8000; raise the read limit for the test:
#   THEMIS_API_READS_PER_MINUTE=100000 docker compose run --rm --service-ports -e THEMIS_API_READS_PER_MINUTE app
uv run poe load-test                                   # hybrid-rerank, 1/2/4 users, 60 s each
uv run poe load-test -e STRATEGY=vector -e VUS=1,4,8   # any strategy and concurrency

# /ask without a language model: the preview server's stand-in model drafts by quoting,
# so this measures everything except the model (search, grading, verification, streaming).
THEMIS_API_ASK_PER_MINUTE=100000 uv run poe preview-page
uv run poe load-test -e TARGET=ask -e VUS=1,2 -e STAGE_S=120
```

Each value in `VUS` is a stage of `STAGE_S` seconds with that many users sending requests back to back. The summary prints `latency_<n>_users` (median, p95, p99, max) and `requests_<n>_users` per stage; throughput is requests divided by `STAGE_S`.

A real model's time is not in the `/ask` numbers: with a local 3B model on a laptop CPU it dominates everything else (minutes per answer, see the answer eval), and one Ollama server answers one request at a time.
