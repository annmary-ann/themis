# ADR-0001: Postgres + pgvector instead of a separate vector database

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Themis needs to store judgment metadata, paragraph text, extracted references, a full-text index and paragraph embeddings, and to query them together: "paragraphs about bail conditions, from 2015 onwards, that mention Section 438 CrPC, ranked by similarity".

The corpus is modest. A decade of Supreme Court judgments is in the tens of thousands of documents and low millions of paragraphs, which fits comfortably on one machine.

## Decision

Use **one Postgres 16 database with the pgvector extension**. Embeddings live in a `vector` column on the paragraphs table with an HNSW index; full-text search uses a GIN index over a `tsvector` column in the same table.

## Alternatives considered

- **A dedicated vector database (Qdrant, Weaviate, Pinecone).** Strong at pure vector search, but metadata and text would live in two systems that must be kept in sync, filters would be split across them, and hybrid search would need a join in application code. Another service to run, back up and monitor, for a corpus that doesn't need it.
- **Elasticsearch / OpenSearch.** Excellent full-text search and capable vector search. Heavier to operate locally, and relational data (judgments → paragraphs → references) fits it less naturally.
- **SQLite with a vector extension.** Simplest to run, but weaker concurrency and less mature vector indexing.

## Consequences

- One system to run, migrate (Alembic), back up and observe. Filters, joins and both indexes are in one SQL query.
- Paragraph text, metadata and vectors are always consistent, because they're written in one transaction.
- Postgres is the default choice in most backend teams, which keeps the project easy to run and to reason about.
- If the corpus grows by orders of magnitude (all High Courts, for example), vector search may need partitioning or a dedicated store. The `Retriever` interface (ADR-0002) keeps that change contained.
