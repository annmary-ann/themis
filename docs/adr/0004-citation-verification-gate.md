# ADR-0004: Citation verification is a hard gate, and declining is a valid answer

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Telling a language model to "only use the provided sources" reduces fabrication but doesn't stop it. Models still cite paragraphs they weren't given, attach the right case to the wrong proposition, or overstate what a paragraph says. In legal research, a fabricated or mismatched citation is the most damaging error possible: it looks authoritative, and the reader may repeat it in an assignment, a brief or a courtroom.

## Decision

Every drafted answer passes through a **separate verification step** before anything final reaches the user:

1. **Existence check (deterministic).** Each cited paragraph ID must be among the paragraphs retrieved for this request. Anything else is removed, including real paragraphs that weren't retrieved, because the draft can't have read them.
2. **Support check.** For each sentence and the paragraph it cites, a local natural-language-inference (NLI) model scores whether the paragraph entails the sentence. Clear passes and clear failures are decided by the NLI score; only the uncertain band in between goes to the LLM judge (ADR-0003).
3. **Pruning.** Unsupported sentences are removed, not rewritten, so verification can't introduce new unchecked claims. A sentence whose removed citation was a word of it ("The Court in [S1] held …") is removed whole too, rather than left with a hole; in a list, only the connective is rewritten (#97).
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

## Implementation notes (#19, 24 Nov 2026)

- **Where it runs.** `verify` is a node of the agent graph between `draft` and the end (`themis.verify`). `Agent` can't be built without a `Verifier`, so there is no code path that skips it.
- **NLI model.** `Xenova/nli-deberta-v3-xsmall`, quantized ONNX (87 MB), run with ONNX Runtime, which fastembed already installs, so there's no new dependency. It reads (cited paragraph, sentence) pairs. The paragraph is read **two sentences at a time**, sliding by one sentence, and the best window counts, because support anywhere in the paragraph is support. A sentence over 120 words is cut into overlapping pieces. A very long paragraph is read in at most 40 windows: those sharing the most words with the sentence being checked.
- **Why sentence windows (#59).** The first version read 300-word windows, and the small model missed even verbatim sentences inside them. On three real paragraphs, only about 2 of 13 quoted sentences reached 0.7 (scores 0.005-0.5), so correct answers were cut down or declined. With windows of 1-3 sentences, 12 of 13 quotes passed and paraphrases scored 0.98-0.99. Fakes (a reversed holding, an invented award, an invented acquittal) stayed at 0.000-0.003. A short window also costs less: about 45-75 ms, against 170 ms for a 300-word window.
- **Exact quotes.** A sentence that repeats one to three consecutive **whole** sentences of the cited paragraph word for word (case, punctuation and the paragraph's own number ignored; at least 6 words) is supported without the model: method `quote`. Whole sentences only. A run of words inside a sentence can drop what reverses it ("It cannot be said that *the police may arrest without warrant in every case*"), so a partial quote still goes to the model. After #59, on the same real paragraphs, all 13 quotes are supported, a paraphrase passes at 0.988, and the 3 fakes stay below 0.003, at about 46 ms per citation.
- **Thresholds.** Entailment ≥ 0.7 passes and < 0.2 fails without asking the LLM (`THEMIS_VERIFY_PASS_AT`, `THEMIS_VERIFY_FAIL_BELOW`). On probe sentences the scores were far from both thresholds: 0.995 for a paraphrase, 0.000 for a contradiction and for an invented holding, 0.001 for an overstated one. The values will be tuned against the answer eval (#24).
- **Sentences.** Drafts are split by line (bullets and paragraphs keep their layout), then into sentences, without breaking after legal abbreviations ("v.", "s.", "Art.", "U.P."). A citation printed after the full stop stays with its sentence.
- **Joint support.** A sentence that cites several sources for different parts of it may be entailed by none of them alone. When that happens, it is checked once against the cited paragraphs together, with the same thresholds and judge. If that passes, every cited label is kept.
- **Uncited sentences** are removed, except ones that say what the sources don't settle, which the draft prompt asks for.
- **Results.** Every decision is a `Check` (sentence, label, paragraph, method `existence`/`uncited`/`quote`/`nli`/`joint`/`judge`, entailment, reason). `AgentResult.checks` carries them whether the agent answers or declines, for the eval harness. The `themis.verify` logger writes one `verified` event per answer (kept, removed, fabricated, judge calls, ms) and one `check` event per decision at DEBUG. Judge calls are recorded in `llm_calls` with purpose `verify`.
- **Tests.** Seven kinds of planted fake citation are each caught, alone and all in one draft: a missing source, `[S0]`, the wrong source, an invented holding, an overstated holding, a real citation next to a fake one, and an uncited claim. The real citations in the same draft survive. The unit tests use a word-overlap stand-in for the model. `THEMIS_RUN_MODEL=1` runs the same cases against the real model.
- **Known limits.** The model reads each drafted sentence on its own, so a sentence that leans on the previous one ("This applies only to ...") can fail even when the paragraph supports it. That costs an answer some text but never adds an unsupported claim. The joint check keeps every cited label, even one that contributes little.

## Changes from the first answer evals (#65, 24 Nov 2026)

The first real runs with qwen2.5:3b (#24) showed the gate discarding correct answers. It never let an unsupported sentence through, but it removed supported ones. Three causes, three changes, none of which relax the check itself:

- **Citation formats.** Asked to cite every sentence, the model wrote `[S1, para 27]` and `[S1, S2]`. Only `[S1]` was recognised, so those sentences counted as uncited. Drafts are now normalised first (`normalise_citations`). Brackets that don't start with a source label, like "[2022] 3 SCR 101", are left alone.
- **Attributions.** Answers say "The court held that …", but the paragraph is the court speaking and never says "the court held". On a real paragraph, the NLI model scored "The court emphasized that the proviso mandates a compelling obligation …" at 0.05, and the same claim without the attribution at 0.99. "The court further clarified that the proviso is not merely directory" went from 0.01 to 0.97. A reversed claim ("the proviso is only directory") stayed at 0.035. The checker now tests the claim without a leading *generic* attribution (`unattributed`: "The court held that", "The Supreme Court further clarified that", …). The reader still sees the sentence as written. Attributions that name a case ("In Arnesh Kumar v. State, the court held that …") are **not** stripped: stripping them would let a claim pinned on the wrong case pass whenever the claim itself is in the paragraph.
- **One citation for several sentences.** A sentence with no citation of its own is checked against the citation of the nearest cited sentence in the same line, or the previous one. It never borrows across lines. The check is identical, so a borrowed citation can keep a supported sentence but cannot keep an unsupported one. If it passes, the sentence is shown with that citation. Borrowed checks carry `inherited: true` and don't count as the draft's own citations in the metrics.

Together with a stricter drafting prompt (one citation per sentence, with an example) and a four-way scope check, this changed the questions re-run:
- **s04** (PC Act sanction period): declined → answered with the holding, 10 of 16 citations verified.
- **k13** (victims' right to be heard): the direct answer and the victim-vs-informant point now survive.
- **k07** (football federation administrators): wrongly out of scope → answered.

The full baseline will measure the effect across all 100 questions.

Still open after these changes, found in the same re-runs:
- **Uncited drafts.** c02 still came back with no citations at all. The prompt helps but doesn't guarantee citations.
- **Case misattribution passes NLI.** c05 kept "The court in Palvinder Kaur and Hanumant held that … hostile witnesses …", but the paragraph *distinguished* those cases and took the rule from Mrinal Das. The NLI model checks the proposition, not who said it. A deterministic check that a named case is the one the paragraph relies on, not one it distinguishes, is a candidate follow-up.
- **Anchors copied into the text.** In c05 the model copied pieces of source anchors into its sentences ("OF DELHI), 2022 INSC 1280, para 67 further held …").

## Case names, and tightening borrowed citations (#67, 25 Nov 2026)

- **Case attribution (`themis.verify.cases`).** Before NLI, every case a sentence names must appear in the cited paragraph or in the cited judgment's title, matched fuzzily on the party names that identify it. It must also not be one the paragraph distinguishes, finds not applicable, overrules or calls per incuriam, unless the sentence says so. Names are read from "A v. B", "A (supra)", "the A case", and "in A" where the sentence credits A with a holding ("the court in A held …", "In A, the court observed …"). "State of …" and "Union of …" parties don't identify a case. c05's sentence crediting the hostile-witness rule to Palvinder Kaur and Hanumant is now removed, and the re-run answer says the court *distinguished* them.
- **Reporter citations (#98, 11 Dec 2026).** A citation the sentence writes out ("1992 SCC 474", "AIR 1953 SC 65", "2022 INSC 105") must appear in the cited paragraph or the cited judgment's title, matched on report series, year and page. NLI reads it as part of a name and never checks it. A wrong one fails like an unnamed case. The answer eval counts the ones no given paragraph contains, and the gate fails if one reaches a final answer.
- **The prompt example leaked.** The #65 citation example ("The court allowed the appeal [S1]. It held that the delay was explained [S2].") was copied into both re-run drafts word for word. The rule now shows the format with placeholders only.
- **Borrowed citations are stricter.** In t08 an uncited "Therefore, a dying declaration needs to be corroborated …" borrowed [S1] and passed. It is the opposite of the law, read through a negation the NLI model misses (#68). Conclusions ("Therefore", "Thus", "Hence", "In summary", …) now never borrow. A borrowed citation needs entailment ≥ 0.9, and an uncertain score fails instead of going to the judge.
- **Splitting.** "Md.", "Mohd.", "Smt.", "Km." and similar no longer end a sentence ("MD. Anowar Hussain").
- **Open:** the NLI model's handling of embedded negation ("it cannot be laid down that X") affects sentences the draft cited itself too. Tracked in #68, which will evaluate a stronger NLI model.

## Frames NLI can't see (#68, 25 Nov 2026)

Judgments state many propositions they don't hold: inside a negation ("it cannot be laid down that X"), as a rejected submission ("the contention that X is misconceived"), as counsel's argument, or as a lower court's view that was reversed. An NLI model finds X in the paragraph and passes a claim of X. On the #68 probe set, xsmall passed 3 of 16 such false claims, and larger models passed more (up to 8): bigger NLI doesn't fix it. Details are in docs/results.md.

**Decision.** After an NLI pass, a deterministic frame check (`themis.verify.frames`) reads the paragraph sentence that best matches the claim. If that sentence frames its content as denied, argued, rejected or reversed, and the claim doesn't keep the frame itself ("there is no rule that …", "counsel argued …", "the High Court held …"), the claim fails with method `frame`. On the probes this takes false passes from 3 to 0 for every model. On held-out key points from the answer set it blocks about 4% of true claims that NLI passes. That's the trade the gate is built to make: a lost true sentence costs completeness, a kept false one breaks the promise. The default stays xsmall.

## Empty claims and stray survivors (#74)

- A "sentence" with fewer than 3 words once labels and markup are removed (`#### S1: [S1]`, a bare `[S2]`) is no claim: method `empty`, never supported. The NLI model scored such an empty hypothesis as entailed (0.98) on a real answer.
- The verifier still only decides support. Whether what survives *answers the question* is the agent's call (`agent/relevance.py`): after the verifier removed 75% or more of a draft, the agent declines if the kept text shares fewer than 2 topic words with the question. Measured by replay in docs/results.md.

## A second reading for passing windows (#100, 10 Dec 2026)

xsmall passed "to convict for poppy straw, the prosecution must prove the plant is papaver somniferum L" at 0.96 against a two-sentence, 120-word paragraph holding that no such test is needed. Read alone, its first sentence contradicts the claim. Nothing in the paragraph is framed, so the frame guard can't help.

**Decision.** When xsmall passes a window of two or more sentences, or scores it in the judge's band, a larger model (DeBERTa-v3-base-mnli-fever-anli, 235 MB, `THEMIS_VERIFY_VETO_MODEL`) rereads that window one sentence at a time. If one sentence contradicts the claim at ≥ 0.9 and none supports it at ≥ 0.5, the citation fails with method `contradiction`. Like the frame guard, it can only remove.

**Rejected:** shorter windows, and the same rereading with xsmall. Both removed many true citations on the saved drafts: xsmall's single-sentence contradiction scores aren't reliable enough to act on. Replayed over all 90 saved drafts, the second reading changes three sentences, all of them this holding stated backwards, and nothing else. It costs about 1.8 s per answer. Details are in docs/results.md.
