# ADR-0005: Audience changes the style of an answer, never its evidence rules

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Themis serves three audiences: the general public, law students, and junior advocates. The same legal question needs very different answers for each:

- The **general public** needs plain language, explained terms and no Latin. "Cognizable offence" means nothing to most people.
- A **law student** needs the holding, the reasoning, the doctrine it builds on, and how later cases treated it.
- A **junior advocate** needs density: holdings, ratio vs obiter where it matters, the statutory provisions, and paragraph pinpoints ready to quote.

The risk in tailoring is that "simpler" quietly becomes "less careful": plain-language summaries that overstate, generalise or drop the qualifications a holding depends on.

## Decision

Add an **`audience` parameter** to `POST /ask` (#37) with three values: `general` (default), `student` and `practitioner`. It is a per-request preference; v1 has no user accounts, so the demo page remembers the choice in the browser.

The audience affects **only the drafting step**: the prompt's instructions on vocabulary, length, structure and what to include. Everything else is identical for all three:

- the same retrieval, filters and number of paragraphs
- the same requirement that every claim cites a paragraph
- the same citation verifier (ADR-0004), with the same thresholds

Plain-language answers still show their citations. The general style presents them as a short "Sources" list with case names and paragraph numbers rather than inline pinpoints, but the underlying claim-to-paragraph links are verified exactly the same way.

## Alternatives considered

- **One style for everyone.** Simpler, but a practitioner-level answer is unusable for the public, and a plain one wastes an advocate's time.
- **Infer the audience from the question.** Fragile: a lawyer can ask a simple question, and a student can phrase things casually. An explicit choice is predictable and easy to test.
- **Separate pipelines per audience.** Would let the evidence rules drift apart. One pipeline with one switch at the drafting step keeps the guarantee uniform.

## Consequences

- The answer eval (#24) reports every metric **per audience**, so it's visible if plain-language answers lose citation precision. The general style is also checked for readability (a readability grade on the answer text).
- Simplifying can make a sentence claim more than its paragraph supports. The verifier treats that like any other unsupported claim and removes it. If the general style loses noticeably more sentences, that's a prompt problem to fix, not a threshold to loosen.
- The audience is a small enum, so adding one later (for example `journalist`) is a new prompt and new eval rows, not a new pipeline.
