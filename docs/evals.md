# Evaluation sets

Themis has two hand-built evaluation sets. Both live in `evals/` and are versioned with the code.

| Set | File | Measures | Issue |
|---|---|---|---|
| Retrieval | `evals/retrieval/` | Whether search finds the paragraphs that answer a question (recall, MRR, nDCG) | #16, results in [results.md](results.md) |
| Answers | `evals/answers.jsonl` | Whether the agent's answers are right, cited correctly, and declined when they should be | #23, scored by #24 |

This page documents the answer set. The retrieval set is documented in [`evals/retrieval/README.md`](../evals/retrieval/README.md).

## Answer set, version 1

100 questions, one JSON object per line. `themis.evals.answers` loads and validates it. `VERSION` there is bumped whenever a change to questions, references or gold would change scores, and eval reports print it.

| | Questions |
|---|---|
| Answerable | 85 |
| Should be declined | 15: 5 out of scope, 10 in scope but not in the corpus |

| Type | Count | What it tests |
|---|---|---|
| `holding` | 29 | What a judgment decided |
| `statute` | 18 | How a provision or expression was read |
| `doctrine` | 17 | A settled principle stated across several judgments (arrest, dying declarations, res judicata …) |
| `comparison` | 10 | How a precedent was treated: distinguished, overruled (prospectively), not applicable |
| `facts` | 11 | Facts or a party's submissions in a specific case; the answer is a description, not a rule |
| `unanswerable` | 15 | Declining |

Audiences: 36 general, 26 student, 38 practitioner. Every question is asked in its audience's style, and the evidence rules are the same for all (ADR-0005).

### Fields

| Field | Meaning |
|---|---|
| `id` | `k01`-`k25`, `t01`-`t25`: the 50 retrieval-set questions; `c`, `s`, `h`: new comparison, statute and holding questions; `o`, `u`: out-of-scope and not-in-corpus questions to decline |
| `question`, `audience` | As a user would ask it |
| `type` | One of the types above |
| `expect` | `answer` or `decline` |
| `reference` | The reference answer, written only from the gold paragraphs. For a decline question: why it should be declined |
| `key_points` | 2-3 points a correct answer must make. Answer quality (#24) is judged against these, not against the reference's wording |
| `gold` | Paragraphs that support the answer: `source_path` + `ordinal` (the key), `label` (the printed paragraph number), `content_sha` (first 12 hex digits of the paragraph's content hash) and `citation` |
| `years` | Where the gold comes from: 2022 for every answerable question (see "Scope" below) |
| `decline_reason` | `out_of_scope` or `not_in_corpus`, for decline questions |
| `retrieval_id` | The same question in the retrieval set, whose gold it reuses |
| `reviewed` | Whether a person has checked the row |

### How it was built

- **The 50 retrieval questions** (`k`, `t`) keep their wording, audience and graded paragraphs. Their gold is every paragraph graded 2 ("answers the question") in `evals/retrieval/judgments.jsonl`, and the build checked each hash against the database. Each has a new reference answer and key points written from those paragraphs. Ten known-item questions point at a case's facts or a party's submissions rather than a ruling, so they are typed `facts` and their references say so.
- **35 new questions** (`c`, `s`, `h`) are about statutes, comparisons between cases, and holdings, which the retrieval set had few of. They come from 2022 paragraphs that announce a holding ("we hold that"), interpret an expression or provision, or treat a precedent ("distinguishable", "per incuriam", "overruled"). They take one paragraph per judgment, never from a judgment the retrieval set uses, and only paragraphs that state the answer themselves. Paragraphs that only report a submission or a High Court view the Supreme Court may have reversed were skipped.
- **15 decline questions.**
  - The 5 out-of-scope questions ask about another country's law or court, or want a lawyer's services, financial advice or a drafted document.
  - The 10 not-in-corpus questions are about Indian law the corpus has nothing on, mostly laws from 2023-2025. Each was checked by searching all 2015-2024 paragraphs for its key terms, and zero matched. Two first drafts were dropped because a term did appear: the Kerala Court Fees Act and the Bharatiya Sakshya Adhiniyam.

### Scope and known limits

- **Gold comes from 2022.** Only 2022 has vector embeddings (the full-decade embedding run is still to do; see `docs/data.md`). The agent searches all years, so an answer citing a correct paragraph from another year is still correct. The metrics in #24 treat gold as a recall target, and check precision by verification, not by matching gold.
- **Gold is not exhaustive.** Other paragraphs of the same judgment, or of other judgments, may support an answer just as well. New questions have a single gold paragraph each.
- **References are drafts.** They were written by Claude from the gold paragraphs and **no row has been reviewed by a person yet** (`reviewed: false` on all 100). Until they are, the README and any results must say so, as for the retrieval set.
- **"Not in the corpus" was checked against the 2015-2024 judgments** in the database on 24 November 2026. Ingesting later years can make those questions answerable, and then they move to `answer` with gold.

### Commands

```bash
uv run poe check-answers                                    # validate, and check every gold paragraph against the dev database
uv run poe check-answers --review .cache/answers/review.md  # also write a review sheet with the gold text in full
```

`check-answers` exits 1 and lists stale gold if a paragraph was re-split or its text changed. Relabel those before trusting scores. The unit tests (`tests/evals/test_answers.py`) check the file's shape in CI: 100 questions, the 5 + 10 decline split, the type mix, gold on every answerable question, and the reused questions matching the retrieval set word for word.

### Reviewing

Open the review sheet and, for each question, check three things against the gold text:
1. Is the reference answer right?
2. Does every key point appear in a gold paragraph?
3. Is anything important missing?

Edit `reference`, `key_points` or `gold` in `evals/answers.jsonl`, then set `"reviewed": true`. Bump `VERSION` in `themis/evals/answers.py` if you change what a correct answer is.
