# Themis architecture

*Status: v1 design, November 2026. Decisions are recorded as ADRs in [`docs/adr/`](adr/). Issue numbers link to the [project board](https://github.com/users/annmary-ann/projects/6).*

## 1. Problem

Legal research runs on citations. A claim about the law is only as good as the judgment paragraph behind it, and the reader needs to find that paragraph to check it.

General-purpose LLM assistants are fluent but unreliable here. They cite cases that don't exist, attach real case names to holdings those cases never made, and state uncertain points with full confidence. For a law student preparing a moot or a junior advocate drafting a submission, one fabricated citation can do real damage, and checking every answer by hand defeats the point of using a tool.

**Themis answers legal research questions from the text of Indian Supreme Court judgments, and never shows a citation it cannot back up.** Every claim cites a specific numbered paragraph. A verification step removes any claim its paragraph doesn't support, and when nothing supported is left, Themis says so instead of guessing.

## 2. Users and audiences

Themis serves three audiences. They ask similar questions but need different answers.

| Audience | Typical question | What a good answer looks like |
|---|---|---|
| **General public** | "Can the police arrest someone without a warrant?" | Plain language, legal terms explained, no Latin, short. Still cited, so they can show a lawyer. |
| **Law student** | "What did the court hold in Puttaswamy about privacy?" | The holding and its reasoning, the doctrine it builds on, how later cases used it, key paragraphs cited. |
| **Junior advocate** | "Authorities on anticipatory bail conditions under Section 438 CrPC?" | Concise and dense: the holdings, ratio vs obiter where it matters, the statutory provisions, paragraph pinpoints ready to quote. |

The audience is a **request parameter**, not an account setting; v1 has no user accounts. The audience changes **how** an answer is written. It never changes what the answer is allowed to claim: every audience gets the same retrieval and the same citation verification ([ADR-005](adr/0005-audience-tailored-answers.md)).

## 3. Scope

**In v1:**
- Supreme Court of India judgments, English only, from the public AWS Open Data dataset (CC-BY-4.0). The year range is chosen in #6.
- Question answering with paragraph-level citations, plus search and judgment lookup.
- Answer generation by either a hosted model or a local model, chosen by one setting ([ADR-003](adr/0003-llm-provider-interface.md)).
- Three audience styles: general, student, practitioner (#37).

**Not in v1 (non-goals):**
- Legal advice. Themis is a research tool and says so in every answer.
- High Courts, tribunals, statutes as a separate corpus, or languages other than English.
- User accounts, saved history, or uploading private documents.
- Predicting case outcomes.

## 4. System overview

```mermaid
flowchart LR
    subgraph Offline ["Offline pipeline (themis ingest)"]
        S3[("AWS Open Data<br/>judgments: PDFs + Parquet metadata")]
        META["Metadata loader<br/>#7"]
        PDF["PDF download +<br/>text extraction #8"]
        SPLIT["Clean + split into<br/>numbered paragraphs #9"]
        REFS["Statute + case<br/>reference extraction #10"]
        EMB["Paragraph embeddings<br/>(local model) #11"]
        S3 --> META --> PDF --> SPLIT
        SPLIT --> REFS
        SPLIT --> EMB
    end

    subgraph Store ["Postgres 16 + pgvector"]
        DB[("judgments · paragraphs<br/>references · embeddings<br/>full-text index · HNSW index")]
    end

    META --> DB
    SPLIT --> DB
    REFS --> DB
    EMB --> DB

    subgraph Online ["Online service"]
        API["FastAPI<br/>/ask (streaming) · /search · /judgments #20"]
        AGENT["LangGraph agent #18"]
        RET["Hybrid retriever<br/>full-text + vector + rerank #13-15"]
        VER["Citation verifier #19"]
        LLM{{"LLM provider switch #17<br/>hosted API | local (Ollama)"}}
        API --> AGENT
        AGENT --> RET --> DB
        AGENT --> LLM
        AGENT --> VER
        VER --> LLM
    end

    USER(["User<br/>audience: general | student | practitioner"]) --> API

    OTEL["OpenTelemetry → Jaeger #26"]
    API -.-> OTEL
    AGENT -.-> OTEL
```

### 4.1 Offline pipeline

Runs as `themis ingest` (#12): every stage in order, or one with `themis ingest <stage>`. Every stage is idempotent, so a failed run resumes instead of starting over; after a failure the later stages are skipped, since each reads what the one before it wrote. Each run writes `reports/ingest-<date>.md` (status, time, counts and failures per stage, then each stage's own report) and logs stage and per-year events, as JSON lines with `THEMIS_LOG_FORMAT=json`.

1. **Metadata (#7):** reads the dataset's Parquet metadata for the chosen years and upserts one row per judgment: title, date, bench, citation, parties, source URL.
2. **Text (#8):** downloads PDFs with retries and a local cache, extracts text with PyMuPDF, and records failures (for example scanned PDFs with no text layer) instead of silently dropping them.
3. **Paragraphs (#9):** removes headers, footers and page numbers, then splits on the judgment's **own paragraph numbers**. Paragraphs are the unit of the whole system: they are what retrieval returns, what answers cite, and what the verifier checks. Each gets a stable anchor such as `[K.S. Puttaswamy v. Union of India, para 169]`.
4. **References (#10):** extracts statute provisions (`Section 438 CrPC`, `Article 21`, `Order VII Rule 11 CPC`) and case citations (SCC, AIR, SCR, INSC) so search can filter by provision. Each judgment's own shorthand ("hereinafter 'the Act'") is read first, every reference records how its statute was found, and cited SCR/INSC judgments are linked when they're in the corpus. See [ADR-0009](adr/0009-reference-extraction.md).
5. **Embeddings (#11):** a local open-source model (bge-small-en-v1.5 on ONNX Runtime), so corpus text never leaves the machine during indexing. Vectors are keyed by paragraph text hash and model, so re-runs and re-splits embed only text that changed; paragraphs longer than the model's 512-token input are cut into overlapping windows that all cite the whole paragraph. See [ADR-0008](adr/0008-paragraph-embeddings.md).

### 4.2 Storage

One Postgres database holds everything: metadata, paragraph text, references, a full-text index (GIN over `tsvector`) and vectors (pgvector with an HNSW index). See [ADR-001](adr/0001-postgres-pgvector.md). Schema changes are Alembic migrations, one per issue that adds a table.

### 4.3 Retrieval

Hybrid by default ([ADR-002](adr/0002-hybrid-retrieval.md)):

1. **Full-text search (#13)** catches exact legal terms: section numbers, case names, Latin phrases. Postgres `tsvector` with legal stop words removed, a partial GIN index, quoted phrases, and minimum-should-match (all terms first, relaxing to half) so natural-language questions are neither too strict nor slow. See [ADR-0010](adr/0010-full-text-search.md).
2. **Vector search (#14)** catches paraphrases: "arrest without a warrant" finds paragraphs about "cognizable offences". Vectors are stored per distinct text; filters become a restriction the HNSW scan checks as it goes (iterative scan), so filtered queries still use the index. See [ADR-0011](adr/0011-vector-and-hybrid-search.md).
3. **Reciprocal rank fusion (#14)** merges the top 50 of each list without having to calibrate their scores against each other.
4. **Cross-encoder reranking (#15)** reorders the top 50 by reading each question and paragraph together. A local MiniLM cross-encoder on CPU scores candidates in fused order within a latency budget; the `hybrid` strategy is the off switch. See [ADR-0012](adr/0012-cross-encoder-reranking.md).

Filters (year range, bench, statute) apply before ranking. All strategies sit behind one `Retriever` interface so the retrieval eval (#16) can compare them on the same gold queries. The default is chosen from those numbers, not assumed.

### 4.4 The agent

A LangGraph graph (#18) with typed state. One request flows through:

```mermaid
flowchart TD
    Q([Question + audience]) --> CLASSIFY[Classify question<br/>and extract filters]
    CLASSIFY --> REWRITE[Rewrite into<br/>search queries]
    REWRITE --> RETRIEVE[Hybrid retrieve<br/>+ rerank]
    RETRIEVE --> GRADE{Enough relevant<br/>paragraphs?}
    GRADE -- "no, first try" --> REWRITE
    GRADE -- "no, after retry" --> ABSTAIN
    GRADE -- yes --> DRAFT[Draft answer in the<br/>audience's style, every<br/>claim cites a paragraph]
    DRAFT --> VERIFY[Verify every citation]
    VERIFY -- "all claims supported" --> ANSWER([Answer + citations])
    VERIFY -- "some unsupported" --> PRUNE[Remove unsupported claims]
    PRUNE --> CHECK{Anything<br/>supported left?}
    CHECK -- yes --> ANSWER
    CHECK -- no --> ABSTAIN([Decline: explain what<br/>was searched and found])
```

**As built (#18).** The graph below is exported from the code by `scripts/export_agent_graph.py` (a test keeps it in sync). It covers classify → rewrite → retrieve → grade → draft, with one retry and a decline path. Verification (#19) slots in between draft and the end.

- **Retry rule:** a retry happens when fewer than 2 relevant paragraphs are found. It declines only if none are found after the retry.
- **Sources:** the draft sees its sources as S1, S2, …, never database ids. Any citation to a source it wasn't given is removed. That is the deterministic half of ADR-0004's existence check.

<!-- agent-graph:start -->
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	classify(classify)
	rewrite(rewrite)
	retrieve(retrieve)
	grade(grade)
	draft(draft)
	verify(verify)
	decline(decline)
	__end__([<p>__end__</p>]):::last
	__start__ --> classify;
	classify -.-> decline;
	classify -.-> rewrite;
	draft --> verify;
	grade -.-> decline;
	grade -.-> draft;
	grade -.-> rewrite;
	retrieve --> grade;
	rewrite --> retrieve;
	verify -.-> __end__;
	verify -.-> decline;
	decline --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
<!-- agent-graph:end -->

The retry loop is bounded (one rewrite) so latency stays predictable. **Declining to answer is a normal, designed outcome**, not an error: an honest "the corpus doesn't settle this" is better than a confident guess.

### 4.5 Citation verification

The defining feature ([ADR-004](adr/0004-citation-verification-gate.md)). For each sentence in a draft:

1. **Existence:** every cited paragraph ID must be one the retriever actually returned for this request. A citation to anything else (including a real paragraph that wasn't retrieved) is removed. This check is deterministic and catches invented citations outright.
2. **Support:** the cited paragraph must entail the sentence. A local natural-language-inference model scores each pair; the LLM judge is used only for pairs the NLI model can't call confidently.
3. **Outcome:** unsupported sentences are removed; if none survive, Themis declines.

Verification results are logged per request, so the eval harness can measure precision of citations before and after verification (#24).

### 4.6 Model providers

Answer drafting and the LLM judge go through one `LLMProvider` interface ([ADR-003](adr/0003-llm-provider-interface.md)) with two implementations:

- **Hosted:** an API model, for the best answer quality.
- **Local:** an open model served by Ollama, so no question or judgment text leaves the machine.

`THEMIS_LLM_PROVIDER=hosted|local` switches between them. Embeddings, reranking and NLI are always local. The interface records tokens, cost and latency per call, and has a response cache so tests and CI run without API calls or cost. Comparing the two providers on the same eval set is part of v1 (#32).

### 4.7 API

FastAPI (#20), `themis serve`; OpenAPI page at `/docs`:

| Endpoint | Purpose |
|---|---|
| `POST /ask` | Question + `audience` → server-sent events: a status update per agent step, then the verified answer, its citations, and a final event with everything (checks, usage). The draft is never streamed, because it isn't verified yet ([ADR-0014](adr/0014-stream-progress-not-drafts.md)) |
| `GET /search` | Search over paragraphs with filters (years, judge, statute and section); strategy `THEMIS_SEARCH_STRATEGY`, default hybrid-rerank |
| `GET /judgments/{id}` | Judgment metadata and paragraphs per opinion |
| `GET /judgments/{id}/paragraphs/{n}` | A numbered paragraph as cited ("para 12"); `?opinion=2` for a separate opinion |
| `GET /paragraphs/{id}` | Any paragraph by id, including unnumbered parts: how answers link their citations |
| `GET /healthz`, `/readyz` | Liveness, and readiness (database reachable, model provider reachable with its model pulled; 503 otherwise) |

Hardening (#21): API keys (`THEMIS_API_KEYS`, as `Authorization: Bearer` or `X-API-Key`; required when `THEMIS_ENV=prod`), per-caller token-bucket rate limits (tight for `/ask`, looser for reads; 429 with `Retry-After`; in memory, one process), a request body cap (413), a Postgres statement timeout for API queries (504), an overall `/ask` deadline (an `error` event), and one error format everywhere: RFC 9457 `application/problem+json` with a stable `code` and a `request_id` that is also sent as `X-Request-ID` and written to the access log. A minimal demo page (#22) is served by the same app.

### 4.8 Evaluation

Quality is measured, not asserted:

- **Retrieval eval (#16):** 50 questions (25 known-item, 25 topic) with graded gold paragraphs pooled from every strategy. Metrics: recall@5/10/20, MRR, nDCG@10, latency, with paired bootstrap intervals. Results and the default-strategy decision: [results.md](results.md).
- **Answer eval (#23, #24):** 100 questions with reference answers and gold paragraphs, including 15 the corpus cannot answer. Metrics: citation precision and recall, groundedness, correct-abstention rate, answer quality, latency and cost per question, reported **per audience** and **per provider**.
- **CI gate (#25):** the "Verifier gate" job runs the verifier with its real NLI model (cached between runs) on every PR: the planted fake citations (#19), the quote and paraphrase probes (#59) and the frame probes (#68) and holdings stated backwards (#100). Any false claim kept, or true probe claims kept falling below a floor (now 10 of 16), fails the build. A replayed answer-level smoke eval isn't possible on hosted runners: retrieval needs the 3.8 GB corpus database, and a cached model reply only matches if retrieval returns the same paragraphs. Eval records now keep each draft with the sources it saw, in order and in full, so baseline drafts can later be replayed through the verifier in CI without a model or database. Full answer evals (`poe eval-answers`) run locally.

### 4.9 Observability

OpenTelemetry (#26, `themis.tracing`) gives one trace per request. FastAPI opens the server span, and Themis adds the request id and caller to it. Below that are the agent run with a span per graph step (counts: queries, candidates, relevant, citations checked, supported and fabricated, judge calls, status), each retrieval call (strategy, filters, hits), each model call (purpose, model, tokens, cost, cached), each citation check (method, entailment) and each SQL statement (text, rows; never its parameters). Question and answer text are never recorded, only their lengths. FastAPI's span does record the URL query, so `/search` terms appear. Traces export over OTLP/HTTP only when `OTEL_EXPORTER_OTLP_ENDPOINT` is set: the compose `app` points at Jaeger (http://localhost:16686). Tests use an in-memory exporter, and nothing is exported otherwise.

## 5. Quality targets

Tentative until the baselines in #16 and #24 exist; the README will report measured numbers either way.

| Target | v1 goal |
|---|---|
| Fabricated citations reaching the user (answer eval) | **0** |
| Citation precision after verification | ≥ 0.95 |
| Correct abstention on unanswerable questions | ≥ 0.80 |
| Retrieval recall@20 (default strategy) | ≥ 0.80 (0.804 for hybrid-rerank, [#16](results.md), grades not yet reviewed) |
| `/search` latency p95 (local stack) | < 300 ms |

## 6. Risks

| Risk | Mitigation |
|---|---|
| Paragraph numbering is inconsistent across decades of judgments | Fallback splitter, hand-checked fixtures (#9), separate opinions (#49, ADR-0013), extraction stats in the ingest report (#12) |
| Scanned PDFs have no text layer | Record and exclude them in v1; report the share (#8). OCR is a later option. |
| The NLI model misjudges legal entailment | Measure it against the LLM judge on the eval set; tune the confidence band that hands off to the judge (#19, #24) |
| Local models answer worse than hosted ones | That's a finding, not a failure: report the gap per audience (#32) |
| Hosted API cost during evals | Response cache; full live runs only on demand (#25) |

## 7. Decision records

| ADR | Decision |
|---|---|
| [0001](adr/0001-postgres-pgvector.md) | Postgres + pgvector instead of a separate vector database |
| [0002](adr/0002-hybrid-retrieval.md) | Hybrid full-text + vector retrieval with rank fusion and a reranker |
| [0003](adr/0003-llm-provider-interface.md) | One LLM provider interface; hosted and local behind a switch |
| [0004](adr/0004-citation-verification-gate.md) | Citation verification is a hard gate, and declining is a valid answer |
| [0005](adr/0005-audience-tailored-answers.md) | Audience changes the style of an answer, never its evidence rules |
| [0006](adr/0006-pdf-text-extraction.md) | Extract text with pypdfium2 (permissive licence), reading yearly archives in memory |
| [0007](adr/0007-paragraph-splitting.md) | Split on the judgment's own paragraph numbers, telling quoted numbering apart |
| [0008](adr/0008-paragraph-embeddings.md) | Embed paragraphs locally with bge-small, keyed by text, windowed to fit |
| [0009](adr/0009-reference-extraction.md) | Extract references with rules and judgment context, and label how each statute was found |
| [0010](adr/0010-full-text-search.md) | Full-text search in Postgres with legal stop words and minimum-should-match |
| [0011](adr/0011-vector-and-hybrid-search.md) | Vector search over per-text embeddings, fused with full-text by reciprocal rank |
| [0012](adr/0012-cross-encoder-reranking.md) | Cross-encoder reranking on CPU with a latency budget |
| [0013](adr/0013-separate-opinions.md) | Split separate opinions, each numbered from 1 |
