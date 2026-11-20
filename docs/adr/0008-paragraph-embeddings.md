# ADR-0008: Embed paragraphs locally with bge-small, keyed by text, windowed to fit

- **Status:** Accepted
- **Date:** 2026-11-20

## Context

Vector search (#14) needs one or more vectors per paragraph. ADR-0003 already fixes that embeddings run locally: indexing the corpus never calls an external API. What's left to decide is which model, how to store vectors, and what to do with paragraphs longer than the model reads.

Constraints measured on the development machine (4-core laptop CPU, no GPU, ~8 GB for Docker) on 2,000 random 2022 paragraphs:

- **Length.** Median 149 tokens, 90th percentile 482; **9% are over 512 tokens**, the input limit of the BGE models. A model silently ignores everything past its limit, so the end of a long paragraph would be unsearchable.
- **Speed.** With batches in database order, bge-small embedded 3.5 paragraphs/s and bge-base 1.3/s. At those rates the full corpus (~355k paragraphs) takes 28 hours with bge-small and 3 days with bge-base.
- **Why so slow.** A batch is padded to its longest input. In database order, almost every batch of 16-32 contains one 512-token paragraph, so the model processes 512 tokens for every paragraph whatever its real length.
- **Change.** The splitter will improve (ADR-0007), and re-splitting a judgment gives its paragraphs new ids. Most of their text doesn't change.

## Decision

1. **Model: `BAAI/bge-small-en-v1.5`** (384 dimensions, MIT licence), run with fastembed on ONNX Runtime. Configurable through `THEMIS_EMBEDDING_MODEL`; `bge-base-en-v1.5` is also supported, for the comparison in #16.
2. **Vectors are keyed by `(model, content_hash, window_index)`**, in a `paragraph_embeddings` table, not by paragraph id. A text is embedded once per model however many paragraphs share it ("Leave granted." appears in hundreds of judgments), and re-splitting reuses every vector whose text is unchanged. Search hits join back to paragraphs through an index on `paragraphs.content_hash`.
3. **Long paragraphs are cut into overlapping windows** of up to 510 tokens (512 minus the model's two special tokens), advancing 446 tokens at a time with 64 tokens of overlap; the last window is aligned to the end of the paragraph. Each window gets its own vector, and a hit on any window returns, and cites, the whole paragraph.
4. **Each chunk of work is sorted by length before batching**, so a batch holds paragraphs of similar length and pads little. Work is committed every 256 texts, so an interrupted run resumes where it stopped.
5. **One vector column for all models, one partial HNSW index per model.** The column is `vector` without a fixed size; each model's index casts to its dimension and covers only its rows (`USING hnsw ((embedding::vector(384)) vector_cosine_ops) WHERE model = '...'`). The search SQL is built in one place (`themis.embedding.store`) so the cast and filter always match the index.
6. **Only the court's own paragraphs are embedded** (numbered and unnumbered). Preambles are the reporter's headnotes, which Themis never cites.
7. **The model sits behind a small `Embedder` interface.** Unit and integration tests use a hash-based fake, so they run on any machine without downloading a model; one opt-in test (`THEMIS_RUN_MODEL=1`) checks the real one.

## Alternatives considered

- **bge-base or nomic-embed-text as the default.** Likely somewhat better retrieval, but 2-3x slower and 2x the memory on this hardware, which makes re-indexing the decade an overnight-plus job. #16 measures whether the quality gain is real on legal queries before paying that cost.
- **Truncate long paragraphs.** Simplest, but the 9% of paragraphs over the limit are often the substantive ones (long reasoning paragraphs), and their conclusions usually come at the end.
- **Re-chunk into fixed-size passages instead of paragraphs.** Would remove the length problem, but breaks the rule that the unit of retrieval is the unit of citation (ADR-0007).
- **A `vector(384)` column on the paragraphs table** (as ADR-0001 sketched). One fewer join, but ties the schema to one model, makes model comparison need a migration, and throws vectors away on every re-split.
- **Hosted embedding API.** Faster and possibly better, but ruled out by ADR-0003: corpus indexing must not depend on an external service or cost money.
- **sentence-transformers on PyTorch.** The reference implementation, but a much larger image and slower on CPU than the quantised ONNX models fastembed uses.

## Consequences

- Re-running the stage costs only the texts that changed; re-splitting the corpus no longer means re-embedding it.
- Adding a model for comparison is a config change plus (for full-corpus use) a migration adding its partial index.
- Retrieval must collapse window hits to one per paragraph, and one text may map to several paragraphs; `nearest()` and #14 handle both.
- fastembed's tokenizer is reached through an internal attribute (`model.tokenizer`) to plan windows. The opt-in model test fails if a fastembed upgrade changes that, and the dependency is pinned below 0.8.
- Measured on 2022 (docs/data.md): 5.8 texts/s, up from 3.5 with length-sorted batches; 39,903 vectors take 162 MB plus a 78 MB HNSW index. The full corpus is about 15 hours on a laptop; the run is resumable and can run unattended or in several sittings.
