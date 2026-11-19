# ADR-0004: Citation verification is a hard gate, and declining is a valid answer

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Telling a language model to "only use the provided sources" reduces fabrication but doesn't stop it. Models still cite paragraphs they weren't given, attach the right case to the wrong proposition, or overstate what a paragraph says. In legal research, a fabricated or mismatched citation is the most damaging error possible: it looks authoritative, and the reader may repeat it in an assignment, a brief or a courtroom.

## Decision

Every drafted answer passes through a **separate verification step** before anything final reaches the user:

1. **Existence check (deterministic).** Each cited paragraph ID must be among the paragraphs retrieved for this request. Anything else is removed, including real paragraphs that weren't retrieved, because the draft can't have read them.
2. **Support check.** For each sentence and the paragraph it cites, a local natural-language-inference (NLI) model scores whether the paragraph entails the sentence. Clear passes and clear failures are decided by the NLI score; only the uncertain band in between goes to the LLM judge (ADR-0003).
3. **Pruning.** Unsupported sentences are removed, not rewritten, so verification can't introduce new unchecked claims.
4. **Declining.** If no supported sentence remains, Themis declines and says what it searched and what it found. This is a designed outcome with its own response type, not an error.

The verifier is not configurable per request. No audience, flag or provider can switch it off (see ADR-0005).

## Alternatives considered

- **Prompting only.** Cheapest, and measurably not enough.
- **LLM judge for every claim.** Simpler to build, but slow, costly, and it's a model grading a model. NLI handles the clear cases quickly and locally; the judge handles only the hard ones.
- **Rewrite unsupported sentences instead of removing them.** Tempting, but a rewrite is new unverified text, which would need verifying again.
- **Show unsupported claims with a warning.** Readers skim past warnings. If it can't be backed up, it doesn't appear.

## Consequences

- Answers are sometimes shorter than a fluent chatbot's, and sometimes Themis declines. That is the product working as intended, and the README says so.
- Every request carries verification data (claims drafted, removed, and why), which feeds the eval harness: citation precision **before and after** verification shows how much the gate is doing (#24).
- Adds latency: an NLI pass per sentence, plus occasional judge calls. Both are traced (#26) and budgeted.
- The CI gate (#25) fails any change that lowers citation precision or lets a planted fake citation through, so the guarantee can't erode quietly.
