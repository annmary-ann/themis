# ADR-0011: Vector search over per-text embeddings, fused with full-text by reciprocal rank

- **Status:** Accepted
- **Date:** 2026-11-22

## Context

ADR-0002 calls for vector search alongside full-text search, merged by reciprocal rank fusion (RRF), all behind one `Retriever` interface. Three details of the stored data shape how vector search has to work:

- **Vectors belong to texts, not paragraphs** (ADR-0008). `paragraph_embeddings` is keyed by `(model, content_hash, window_index)`, so a text repeated across judgments ("Leave granted.", a standard order) is embedded once, and a long paragraph has several overlapping windows.
- **Filters live elsewhere.** Year and bench are on `judgments`, statutes on `paragraph_references`. A plain HNSW search returns the nearest N vectors and then filters them, which can leave far fewer than N results when the filter is selective.
- **Coverage is partial.** On the dev machine only 2022 is embedded (the decade takes about 15 hours on CPU), while full-text covers 2015-2024.

## Decision

**Vector search** (`themis.retrieval.vector.VectorRetriever`):

1. Embed the question with the corpus model and its query prefix.
2. Turn the filters into a content-hash subquery (the same `filter_sql` full-text uses, so a filter means the same thing in both) and pass it to `nearest()`. With a restriction, pgvector's iterative scan (`hnsw.iterative_scan = relaxed_order`) keeps walking the graph until enough rows pass, so the index still serves filtered queries.
3. The best window stands for its text. Map each text back to every paragraph with that text that passes the filters (headnotes excluded); they share the text's score, `1 - cosine distance`.

**Hybrid search** (`themis.retrieval.hybrid.HybridRetriever`): ask each strategy for its top 50 (`DEPTH`, the reranker's input size in ADR-0002) and fuse with RRF, `score = Σ 1 / (60 + rank)`. Each hit records its rank in each list, so the eval and the CLI can show which strategy found it.

**One factory** (`themis.retrieval.strategies.build_retriever`) builds `fulltext`, `vector` or `hybrid` by name for the CLI, the benchmark and the eval harness. The embedding model is loaded only for strategies that need it.

The CLI default stays `fulltext` until the retrieval eval (#16) picks one.

## Alternatives considered

- **Join judgments into the vector query and filter after the scan.** Simple, but a selective filter (one judge) returns a handful of results or none. Iterative scan does the same join without the shortfall.
- **Store vectors per paragraph.** Simpler mapping, but duplicates vectors for every repeated text and redoes the embedding work ADR-0008 avoided.
- **Weighted score blending.** Rejected in ADR-0002: cosine similarity and `ts_rank_cd` aren't on one scale, and the blend weight would need tuning per query type.
- **Hide hybrid results from years without embeddings.** Would make hybrid silently narrower than full-text. Instead, coverage is documented: in those years a hybrid hit can only come from full-text.

## Consequences

- Measured on the dev database (2015-2024 full-text, 2022 vectors; 50 queries × 5 runs, warm): full-text p95 17 ms, vector p95 45 ms, hybrid p95 86 ms (see docs/data.md). Hybrid pays for two searches at depth 50.
- A spot check shows the split ADR-0002 expected. For "can the police arrest someone without a warrant", vector search's top 5 are all about arrest powers, while full-text also ranks long closing paragraphs that happen to contain the words. RRF keeps some of that noise at ranks 4-5. The reranker (#15) is meant to remove it, and #16 measures whether it does.
- Until the remaining nine years are embedded, vector and hybrid results lean towards 2022. Evals run on 2022, where coverage is complete.
- `hnsw.max_scan_tuples` (pgvector default 20,000) bounds the iterative scan. A filter matching very few embedded texts can return fewer than `limit`. If this shows up in the eval, raise the bound or switch to an exact scan for small filtered sets.
