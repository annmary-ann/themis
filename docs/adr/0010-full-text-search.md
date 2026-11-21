# ADR-0010: Full-text search in Postgres with legal stop words and minimum-should-match

- **Status:** Accepted
- **Date:** 2026-11-22

## Context

ADR-0002 makes full-text search one half of hybrid retrieval: it catches exact terms that embeddings blur ("Section 438", "res judicata", party names). It has to be fast (p95 under 100 ms over the 2015-2024 corpus, about 300k court paragraphs), filterable by year, judge and statute, and behind the same `Retriever` interface as the other strategies.

Measured on the 2022 court paragraphs (34,021):

- Postgres ranking (`ts_rank_cd`) counts every matched term equally; it has **no inverse document frequency**. Legal boilerplate is extremely common: "court" is in 52% of paragraphs, "case" 35%, "appellant" 29%, "respondent" 22%, "learned" 18%. A query containing such a word matches half the corpus, and the word adds as much to a paragraph's score as "anticipatory" does.
- **Natural-language queries don't suit AND or OR.** "bail for an undertrial held in jail for years without trial" matched 2 paragraphs with every term required, and 6,819 with any term allowed. OR also costs about 14 µs per matched row for ranking: 96 ms for that one query on 2022 alone, which would be about 1 s on the decade.

## Decision

1. **A generated `search_vector` column** on `paragraphs`: Postgres's English configuration (stemming, English stop words) with **legal stop words removed** by `ts_delete` on their stemmed lexemes. No custom dictionary file is needed on the server, so CI and any Postgres image work unchanged. A **partial GIN index** covers only the court's paragraphs (`kind <> 'preamble'`), since headnotes are never returned.
2. **Legal stop words are procedural filler only:** court, case, appellant/appellate, respondent, learned, counsel, said, therefore, however, upon, also, would, may, made, judgment, honorifics (Hon'ble, Shri, Smt, Mr, Ms, Dr) and drafting words (aforesaid, herein, hereinafter, thereof, wherein, supra, versus). Common but meaningful words stay ("section", "act", "high", "right", "law"): "High Court" and "right to privacy" need them. The list lives in `themis.retrieval.stopwords`; migration 0007 freezes a copy, and a test keeps the two equal and checks each word still stems to its listed lexeme.
3. **Minimum-should-match, strict first.** A query's loose terms must match at least *k* at a time: first all of them, then one fewer, stopping at the first level with enough results and never below half the terms (one, for queries of one or two terms). "At least *k* of *n*" is an OR of *k*-term ANDs, which the GIN index answers directly. Specific queries finish at the strict levels in 1-3 ms; the OR scan never happens. Match terms are capped at 8; extra terms still count in the ranking.
4. **Quoted text is a phrase** that must match in order (`<->`). A stop word inside a phrase keeps its gap (`'suprem' <3> 'india'`), so "Supreme Court of India" matches even though "court" isn't indexed. When a query has phrases, they are required and the loose terms may relax to none.
5. **Ranking** uses `ts_rank_cd` over every term and phrase, normalised by paragraph length, so paragraphs matching more of the query rank higher.
6. **Filters** (year range, judges on the bench, statute or provision) are SQL conditions on the same query, so the GIN index and the filters combine in one plan. The statute filter is #10's `StatuteFilter`, which excludes inferred references by default.
7. **Plans are built for each query's values** (`SET LOCAL plan_cache_mode = force_custom_plan`). After five executions psycopg prepares a statement, and Postgres may then reuse a generic plan that ignores the filter values: a judge-filtered search went from 30 ms to 280-400 ms from its sixth run on. With custom plans every run took 26-34 ms. Bulk-loading stages also run `ANALYZE` when they finish, since stale statistics after loading 250k paragraphs caused the same kind of bad plan (286 ms instead of 22 ms).
8. **`Retriever` interface** (`themis.retrieval.base`): `search(conn, query, filters, limit) -> list[Hit]`, where a hit is a paragraph id, judgment id and score. #14's vector and hybrid retrievers implement the same interface.

## Alternatives considered

- **BM25 via an extension (ParadeDB `pg_search`, `pg_bm25`).** Proper IDF and better ranking out of the box, but it needs a different Postgres image (ours is `pgvector/pgvector:pg16`, also used in CI) and another extension to operate. Worth revisiting if #16 shows full-text ranking is the weak link.
- **Elasticsearch / OpenSearch.** Better full-text, but a second datastore to keep in sync, rejected in ADR-0001.
- **A stop-word dictionary file** (`english_legal.stop` in `tsearch_data`). The standard way, but the file must be installed on every Postgres server, including CI's service container.
- **`websearch_to_tsquery` (AND by default).** Too strict for natural-language questions: 2 hits for the undertrial query.
- **Plain OR.** Best recall, but ranks most of the corpus for common queries: about 1 s per query at decade scale.
- **IDF-weighted query terms from a lexeme statistics table.** Better ranking without an extension, but more machinery; hybrid fusion and the cross-encoder reranker (#14, #15) address ranking quality, and #16 will show whether this is needed.

## Consequences

- Full-text search is fast enough to run on every query, and its results are precise enough to fuse with vector search.
- Ranking still lacks IDF among the remaining terms: a moderately common word counts as much as a rare one. #15's reranker is the intended fix, and #16 measures how much it matters.
- Words removed as stop words can't be searched for at all, even in phrases (they only keep their gap). Searching for the word "court" itself is impossible, which is acceptable for this corpus.
- Changing the stop list means a new migration, because the column expression rewrites every row.
