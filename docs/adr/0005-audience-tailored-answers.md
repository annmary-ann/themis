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

## Implementation notes (#37, 24 Nov 2026)

- **One rule block, three styles.** `themis.agent.prompts.CITATION_RULES` is the same text in every draft prompt. `STYLES` holds what changes: the instructions and a token cap for each audience. General is 120-250 words, starts with a direct answer, and explains unavoidable terms in the same sentence using what the sources say about them. Student is 250-450 words: holding, then reasoning (provision, how it was read, authorities relied on or distinguished), then application and limits. Practitioner is 150-350 words, dense: holding, provision, conditions and exceptions, treatment of authority, ratio vs observation when the source makes it clear, the court's own words for the operative rule, cited bullets allowed. The rules tell the model to simplify the words, never the meaning, and to keep conditions and exceptions. They also say no headings, because an uncited heading would be removed by the verifier anyway.
- **Layout after verification.** `themis.agent.present.render` lays out the verified text for the audience and only moves citation markers. General and student get numbered markers in reading order plus a "Sources" list. Practitioner gets each marker replaced by its full pinpoint (`[A v. B, 2022 INSC 1, para 21]`). A test checks the words are unchanged. `AgentResult.display` carries the result; the API sends it in `answer` and `final` next to the canonical `[S1]` text, and the CLI prints it.
- **Proof of sameness.** Tests run the same question for all three audiences and assert the same search calls, the same sources and thresholds (0.7 / 0.2) given to the verifier, the same checks, and identical prompts at every step except drafting. A simplified sentence that overstates its source is removed like any other.
- **Not done here.** Showing three real answers needs a language model; none is installed yet. `poe audience-demo "<question>"` writes them to `reports/audiences-<date>.md` once one is. The demo page's audience selector is part of #22.
