# Changelog

All notable changes to Themis. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-06

First release: a legal research agent over Indian Supreme Court judgments (2015-2024) that checks every sentence of an answer against the paragraph it cites, and runs free on a laptop.

### Try it
- One command: `docker compose --profile demo up` downloads a prebuilt corpus snapshot (331 MB, SHA-256 pinned), restores it and serves the page, with a local model through Ollama (#90).
- Free Hugging Face Space recipe: the whole stack in one CPU container (#31).

### Corpus
- Judgment metadata from the AWS Open Data dataset (CC-BY-4.0), 7,858 judgments (#7).
- PDF download and text extraction with pypdfium2 (#8, ADR-0006).
- Splitting into the judgments' own numbered paragraphs: quoted paragraphs, sub-paragraphs, margin letters, unnumbered openings (#9, ADR-0007); separate opinions each numbered from 1 (#49, ADR-0013); a list that carries on the numbering, and no paragraph over 10,000 words (#51). 263,910 paragraphs.
- Statute and case references extracted by rules, 91% precision on a held-out review (#10, ADR-0009).
- Local paragraph embeddings (bge-small-en-v1.5) in pgvector (#11, ADR-0008).
- `themis ingest`: every stage in one idempotent, resumable command with a report (#12).

### Search
- Full-text search with legal stop words, phrases and filters (#13, ADR-0010); vector and hybrid search (#14, ADR-0011); cross-encoder reranking within a latency budget (#15, ADR-0012).
- Retrieval eval: 50 questions, 1,115 graded paragraphs; default hybrid-rerank, nDCG@10 0.761 (#16).

### Answers
- One provider interface for local (Ollama) and hosted (any OpenAI-compatible API) models, with retries, cache and cost tracking (#17, ADR-0003); `THEMIS_OLLAMA_THINK` for reasoning models (#32).
- LangGraph agent: classify, rewrite, retrieve, grade, draft, with one retry and a decline path (#18).
- Citation verifier: existence, NLI entailment in sentence windows, exact quotes, case-name attribution, frame guard, statute check, LLM judge for the uncertain middle; unsupported sentences removed (#19, #59, #67, #68, #79, #81, ADR-0004).
- Answers kept through the gate: citation formats, borrowed citations, re-asking uncited drafts, dropping invented section numbers (#65, #72, #83); declines when what survives doesn't answer (#74); neighbour paragraphs for the grader (#77).
- Three audiences with the same checks: general, student, practitioner (#37, ADR-0005).

### Service
- FastAPI with streamed progress, never streamed drafts (#20, ADR-0014); API keys, rate limits, size and time caps, RFC 9457 errors (#21); keep-alive comments during long steps, and work stops when the client leaves (#31).
- Demo page: plain HTML/JS, strict CSP, every citation opens its paragraph (#22, #84).
- OpenTelemetry traces for every request, step, search, model call, citation check and SQL statement, in Jaeger (#26).

### Quality
- 100-question answer set with gold paragraphs (#23) and an eval harness that scores draft and verified answer separately (#24).
- CI: lint, strict mypy, tests, secret scan, a verifier gate on the real NLI model, and a replay of saved drafts through the current verifier (#3, #25).
- Load test with k6 for `/search` and `/ask` (#27).
- Results with method and caveats: [docs/results.md](docs/results.md).

[1.0.0]: https://github.com/annmary-ann/themis/releases/tag/v1.0.0
