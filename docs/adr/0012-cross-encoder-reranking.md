# ADR-0012: Cross-encoder reranking on CPU with a latency budget

- **Status:** Accepted (model and depth to be confirmed by the retrieval eval in #16)
- **Date:** 2026-11-22

## Context

ADR-0002 puts a cross-encoder over the top 50 fused results. Rank fusion leaves noise near the top. For "can the police arrest someone without a warrant", hybrid search ranked two closing paragraphs ("the appeal is dismissed…") in its top 5 because they share words with the question (ADR-0011). A cross-encoder reads the question and the paragraph together, so it can tell the difference. It is also far more expensive than either search. Everything here runs on a laptop CPU (Ryzen 5 7520U, 8 threads, Docker with 8 GB), and court paragraphs vary a lot in length: median ~118 words, up to 1,000+.

Measured on 50 random 2022 court paragraphs (fastembed / ONNX Runtime, 8 threads, as shipped: 512-token limit, batches of 8):

| Model | Size | 50 paragraphs |
|---|---|---|
| ms-marco-MiniLM-L-6-v2 | 80 MB | 5.1 s |
| jina-reranker-v1-tiny-en | 130 MB | 4.7 s |
| jina-reranker-v1-turbo-en | 150 MB | 6.9 s |
| ms-marco-MiniLM-L-12-v2 | 120 MB | 10-14 s |
| bge-reranker-base | 1.04 GB | 31 s |

Then, for MiniLM-L-6:

| Change | 50 paragraphs |
|---|---|
| sorted by length, batches of 8 | 2.9 s |
| + cut to 256 tokens | 1.8 s |
| + cut to 128 tokens | 1.2 s |
| groups of 10 in fused order, one text per call, 256 tokens | **1.5 s** |

Padding, not model size, was the biggest cost: a batch is padded to its longest member. The second-biggest cost was tokenizing: the tokenizer reads a whole text before cutting it, and 1,120 court "paragraphs" are over 2,000 words (3 are over 100,000, judgments the splitter didn't divide). One of those took 1.5 s to tokenize, so texts are cut to 10 characters per allowed token before tokenizing.

## Decision

- **Model:** `Xenova/ms-marco-MiniLM-L-6-v2` (MS MARCO passage ranking, Apache-2.0), run locally with fastembed. No new dependency and no API. The other four are registered so #16 can compare them.
- **Input:** question + paragraph cut to **256 tokens** (`THEMIS_RERANK_MAX_TOKENS`), after a character cut of 10 × that. Most paragraphs fit whole. Long ones keep their opening, which usually states the point.
- **One text per model call.** With no padding, this beat every batch size tried.
- **Depth 50** (`THEMIS_RERANK_DEPTH`), scored **in fused order, 5 at a time**.
- **Latency budget** (`THEMIS_RERANK_BUDGET_MS`, default 1,500 ms, 0 = none) for the whole search, fused retrieval included. Before each group, if the time so far plus the previous group's duration would pass the budget, stop. Unscored candidates follow the scored ones in fused order. Because the best fused candidates are scored first, a budget cut drops the least promising ones.
- **Switch:** `hybrid-rerank` is a strategy of its own. Choosing `hybrid` switches reranking off, and the model is then never loaded. `RerankedRetriever` wraps any `Retriever`, so `fulltext-rerank` and similar combinations are one line each if #16 wants them.

## Alternatives considered

- **bge-reranker-base / MiniLM-L-12.** Likely more accurate, but 6-20× slower on this CPU, well past any interactive budget. Worth revisiting with a GPU or a hosted reranker behind the same `Reranker` interface.
- **Reranking only the top 20.** Halves the cost, but the paragraphs fusion misplaces most often sit at ranks 10-40. The budget already trims depth when time runs short. #16 can test a lower depth.
- **Scoring the best embedding window instead of the paragraph's opening.** Better for long paragraphs, but full-text hits have no window. Revisit if the eval shows long paragraphs losing.
- **A hosted reranker (Cohere, Voyage).** Fast and strong, but adds a paid API to every search, and the project's default is local and free (ADR-0003 keeps hosted models optional).

## Consequences

- Reranked search over the decade: p50 1.35 s, p95 1.52 s, max 1.82 s (50 queries × 2 runs), against p95 86 ms for hybrid. The budget holds to within one group of 5. That is acceptable next to an LLM answer that takes several seconds, but not for search-as-you-type. The API can expose both strategies.
- On the arrest question, reranking dropped the closing-paragraph noise: all of its top 5 are about arrest powers, pulled up from fused ranks 1, 10, 11, 9 and 19.
- Hits carry `base_rank`, and `reranked: false` when the budget cut them off, so the eval can report how often the budget bites.
- The quality effect (recall@k, MRR, nDCG of hybrid vs hybrid-rerank) is measured on the labelled set in #16, which also confirms or replaces the model, depth and token limit.
- **Update (#16):**
  - Reranking lifts nDCG@10 from 0.661 (hybrid) to 0.729, a significant gain.
  - Without a time limit it reaches 0.778, the best of all strategies. Inside the 1.5 s budget it scores only part of its candidates, which leaves it statistically tied with plain vector search.
  - Depth 20 fits the budget better than 50 at no measurable loss, so the default depth is now 20.
  - Because the budget cuts by time, results vary slightly between runs (nDCG@10 ±0.02).
  - See [results](../results.md).
