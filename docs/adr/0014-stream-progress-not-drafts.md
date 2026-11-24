# ADR-0014: The API streams progress, never the unverified draft

- **Status:** Accepted
- **Date:** 2026-11-24

## Context

`POST /ask` takes seconds to minutes. It classifies the question, searches (with a rerank of about 1.5 s), grades, drafts with the language model, then verifies every citation (ADR-0004). The architecture plan (section 4.7) said the endpoint would stream "answer tokens". Chat interfaces usually stream the model's output as it is generated, so the reader sees words straight away.

Here those words would be the draft. The draft hasn't been verified yet. It can cite sources it wasn't given or claim what a paragraph doesn't say, and the verifier exists to remove exactly that. If the draft were streamed, every fabricated citation the verifier later removes would already be on the reader's screen. ADR-0004 says nothing unverified reaches the user.

## Decision

`POST /ask` returns server-sent events, but streams **progress, not text**:

1. `status` after each agent step (classify, rewrite, retrieve, grade, draft, verify, decline). Each carries a short message ("Searching for: ...", "12 paragraphs are relevant", "5 of 6 citations are supported") and the step's numbers.
2. `answer`, the verified text, sent once, only when Themis answers.
3. `citations`, each with the paragraph it points to and a link to open it (`/paragraphs/{id}`).
4. `final`, with everything at once: status, text, citations, reason, queries tried, every verification check, and model usage (calls, tokens, cost, time). A client that doesn't want a stream reads only this event.
5. `error` replaces the remaining events if something fails after streaming has started. It names the error type, not internals, which go to the log.

A request that can't start at all, because no language model is configured, gets a plain `503` before any streaming.

## Alternatives considered

- **Stream draft tokens, then send a correction.** Fastest-looking, but it shows the fabrications the product promises never to show, and readers rarely notice a correction.
- **Verify sentence by sentence while the draft streams.** Possible later: send each sentence once it is verified. It needs the draft to stream from the model and the verifier to run per sentence in step with it. That's more moving parts than v1 needs, and the eval harness (#24) should first show where the time goes.
- **No streaming, one JSON response.** Simplest, but a minute of silence reads as a hang. Status events show the work happening.

## Consequences

- The first answer text arrives only when the whole answer is ready. Status events show the work in the meantime. The demo page (#22) shows them as a progress list.
- The `final` event duplicates `answer` and `citations`, so a client can ignore everything else.
- Sentence-by-sentence streaming stays open as an optimisation that keeps this guarantee.
