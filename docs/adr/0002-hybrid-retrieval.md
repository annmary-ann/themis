# ADR-0002: Hybrid retrieval with rank fusion and a reranker

- **Status:** Accepted. The retrieval eval (#16, [results](../results.md)) confirmed hybrid + rerank as the default; vector alone is statistically tied at 1/30 of the latency on CPU.
- **Date:** 2026-11-19

## Context

Legal questions mix two kinds of language:

- **Exact terms** that must match literally: "Section 438", "Article 21", "Puttaswamy", "res judicata". Embedding models often blur these; "Section 438" and "Section 439" look almost identical to them, but they're different provisions.
- **Concepts in everyday words**: "arrest without a warrant" should find paragraphs about "cognizable offences", and a general-audience user won't use the court's vocabulary at all.

Full-text search is good at the first and poor at the second. Vector search is the reverse.

## Decision

Run **both** and combine them:

1. Full-text search (Postgres `tsvector`) and vector search (pgvector) each return a ranked list, with the same filters applied.
2. **Reciprocal rank fusion (RRF)** merges the lists by rank position, so the two systems' scores never need calibrating against each other.
3. A **cross-encoder reranker** reads the question with each of the top 50 fused paragraphs and reorders them.

Every strategy (full-text only, vector only, hybrid, hybrid + rerank) implements one `Retriever` interface.

## Alternatives considered

- **Vector search only.** Simplest, but misses exact provisions and case names, which are the most important tokens in a legal query.
- **Full-text only.** Misses paraphrases, which hurts general-audience questions most.
- **Weighted score blending.** Needs scores normalised onto one scale and weights tuned per query type. RRF avoids both.
- **No reranker.** Faster, but rank fusion alone often leaves the best paragraph at rank 5–10, and the agent only reads the top few.

## Consequences

- Better recall on both kinds of query, at the cost of two searches and a reranking pass per request. The reranker has a latency budget and can be switched off.
- The retrieval eval (#16) compares all four strategies on the same gold queries; the default is whichever wins, and the comparison table goes in the README.
- Because strategies share an interface, a future retriever (a different embedding model, or a citation-graph boost) is a new class, not a rewrite.
