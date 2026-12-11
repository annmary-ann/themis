# Changelog

All notable changes to Themis. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-11

The first release: a legal research agent over Indian Supreme Court judgments (2015-2024) that checks every sentence of its answer against the paragraph it cites, and removes what the paragraph doesn't support before the reader sees it. It runs on a laptop with a free local model. Measured results are in [docs/results.md](docs/results.md).

### Corpus and search
- Ingest pipeline: judgment metadata and PDFs from the AWS Open Data dataset, text extraction, and splitting into numbered, citable paragraphs, with separate opinions numbered on their own (#7–#9, #49, #51). One command runs every stage and writes a data quality report (#12).
- Statute provisions and case citations extracted from every paragraph (#10), and paragraphs embedded locally into pgvector (#11).
- Full-text, vector (bge-small) and hybrid search behind one `Retriever` interface, with cross-encoder reranking under a latency budget (#13–#15). Hybrid with reranking is the default, chosen on a 50-question graded retrieval set (#16): recall@20 0.809, MRR 0.970.
- Corpus snapshot `snapshot-v1` (7,858 judgments, 263,910 paragraphs, 2022 embeddings) for a one-command demo (#90).

### Agent
- LangGraph agent: classify scope, rewrite into search queries, retrieve, grade relevance (retrying once), draft with a label on every sentence (#18).
- Answers for three audiences, the general public, law students and practitioners, under the same checks (#37).
- One provider interface for local (Ollama) and any OpenAI-compatible hosted model, with retries, a response cache and cost tracking (#17).
- Declines instead of guessing, with one plain sentence on why:
  - when nothing in the answer survives verification, or what survives doesn't answer the question (#74, #84);
  - when the judgments never mention the Act the question names (#79);
  - when the answer is only a lower court's ruling or a party's argument (#101);
  - when the question is about another country's law, before any model call (#99).
- Drafts without citations are asked once more for them (#72); section numbers the question doesn't give are dropped from search queries (#83); the grader also sees the paragraphs next to the best hits (#77).

### Citation verifier
- Every sentence is checked against the paragraphs it cites, and unsupported sentences are removed whole. Citations to sources the model was never given are dropped (#19).
- Entailment by a local NLI model over sentence windows; whole sentences quoted word for word pass (#59). An LLM judge decides only the uncertain middle.
- Case names must appear in the cited paragraph and not be ones it distinguishes or overrules (#67). Reporter citations written out ("1992 SCC 474") must appear in the cited paragraph or its title (#98).
- A frame guard fails claims a paragraph states only to deny, reject or reverse (#68). A larger NLI model rereads passing windows sentence by sentence and removes a holding stated backwards (#100).
- Removing a citation never leaves a hole in a sentence (#97); citations with a possessive stay in their own sentence (#81).

### Service
- FastAPI service that streams each step's progress, never the unchecked draft, then the verified answer (#20, ADR-0014).
- API keys, rate limits, size and time caps, one error format (#21).
- Plain-HTML demo page with a strict Content-Security-Policy: ask, watch each step, open every citation (#22). Saved example answers for the hosted image (#31).
- OpenTelemetry traces across the pipeline, exported to Jaeger in the compose stack (#26).
- `docker compose --profile demo up` starts everything and loads the snapshot (#90). A free Hugging Face Space image (#31).

### Evaluation and CI
- Answer eval set of 100 questions with references and gold paragraphs (#23), and a harness that scores draft against verified answer (#24). On the 20-question sample with qwen2.5:3b, 76% of answerable questions get a real answer, up from 47%, and no unsupported sentence or fabricated citation reaches the reader.
- Local model comparison (#32) and load tests with k6 (#27).
- CI on every PR: lint, type check, tests, secret scan, Postgres integration, Docker build, and a verifier gate that replays saved drafts through the current verifier with the real NLI model and fails on a quality drop (#25).

[1.0.0]: https://github.com/annmary-ann/themis/releases/tag/v1.0.0
