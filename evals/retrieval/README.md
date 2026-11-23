# Retrieval eval data (#16)

| File | What it holds |
|---|---|
| `queries.jsonl` | 50 questions: `id`, `query`, `audience` (general / student / practitioner), `kind` (`known-item` with its `seed` paragraph, or `topic`), year range (2022). |
| `judgments.jsonl` | One graded paragraph per line: `query_id`, `source_path` + `ordinal` (the paragraph key), `label`, `content_sha` (first 12 hex digits of the paragraph's content hash), `grade` (2 answers / 1 helps / 0 not relevant), `reason`, `reviewed`. |
| `excluded-judgments.txt` | 2022 judgments left out of rankings and grading because #51 will re-split them. |

Paragraphs are keyed by judgment path and ordinal, not database id, so the labels survive a database rebuild. If a later splitter changes a graded paragraph, its content hash no longer matches and the eval stops with a list of stale labels instead of scoring against different text.

## Commands

```bash
uv run poe eval-retrieval                    # score all strategies; Docker, dev database
python scripts/retrieval_pool.py             # pool the top 10 of every strategy for grading
python scripts/retrieval_judgments.py GRADES # add grades for newly pooled paragraphs
```

A new strategy or setting must be pooled and its new candidates graded before its scores are compared. Otherwise its unjudged paragraphs count as misses (see `docs/results.md`, "Pooling matters").

## Reviewing grades

All grades were drafted by Claude (`reviewed: false`). To review one, check the paragraph against the question, correct `grade` (and `reason`) if needed, and set `"reviewed": true`. The eval reports how many grades have been reviewed, and the README should say so until all have.
