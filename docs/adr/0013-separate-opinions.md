# ADR-0013: Split separate opinions, each numbered from 1

- **Status:** Accepted
- **Date:** 2026-11-23

## Context

The splitter (ADR-0007) assumes a judgment has one numbering sequence. Constitution Bench and other larger-bench judgments often hold several opinions: the lead opinion, concurrences, dissents, and sometimes an "Order of the Court" at the end. Each restarts at 1. Version 1 of the splitter treated a restart as a quoted list, so every later opinion was glued onto the previous opinion's last paragraph.

The retrieval work (#15) found the damage: across 2015–2024, 1,120 "paragraphs" ran over 2,000 words and 113 over 10,000, in 95 judgments. The biggest was Aadhaar (2018 INSC 880), whose "paragraph" 446 held 207,310 words: the rest of the lead opinion plus Bhushan, J.'s concurrence and Chandrachud, J.'s dissent. In Sabarimala (2017 INSC 1040), para 145 ran into "R. F. NARIMAN, J. (Concurring) 1. …" and reached 84,705 words. A paragraph that size can't be embedded or reranked usefully (both read only its first few hundred tokens), and "para 145" can't be cited.

Annexures were a second cause: appended schedules and tables were glued to the last numbered paragraph (29 of the 113).

Telling a new opinion apart from a quoted numbered list is the hard part. Judgments quote numbered statutes, questionnaires and lower-court orders all the time, often right after a judge's name appears in a running header.

## Decision

A judgment is split into **opinions** before its paragraphs are numbered (`find_opinions`). A new opinion starts only when all of these hold:

1. **An author line.** A judge's name on its own line in capitals, tolerating OCR noise ("R. F. NARIMAN, .J.", "KURIAN,· J.:", "DR. D. Y. CHANDRACHUD, J. (Concurring)"), the mixed-case style of newer reports ("J.B. Pardiwala, J."), or "ORDER OF THE COURT". Names in running text ("as Bhagwati, J. observed") never match.
2. **Numbering that restarts at 1** within 80 lines of it (room for a table of contents), running at least 5 paragraphs. An "Order of the Court" can be shorter.
3. **The opinion before it is usable on its own.** Otherwise the name labels the current opinion instead of ending it.
4. **The previous numbering doesn't carry on afterwards.** If the old opinion's next three numbers still turn up later, the "new opinion" was a list it quoted. Gaps in the new numbering normally mean lost paragraph starts. A gap that lands exactly on the old opinion's next number ("1. 2. 3." then "5." after paragraph 4) is the old numbering resuming.
5. **A different judge.** The same surname again is a running header or a signature.

Bracketed names ("[A. K. SIKRI, J.]") are usually running headers or closing signatures. Without a restart after them, they name the opinion they sit in. That is how most lead opinions get their author, since the reports name the lead judge only in the headnote or not at all.

Each paragraph stores its `opinion` number (1-based) and, when the judgment has more than one opinion, an `opinion_label` such as "R. F. Nariman, J." or "Order of the Court". Labels repeat across opinions, so citations name the author: "[Navtej Singh Johar v. Union of India, 2018 INSC 790, para 12, R. F. Nariman, J.]". `judgment_splits.opinion_count` records how many opinions were found (migration 0008).

Two smaller rules:

- **Annexure headings** ("ANNEXURE A", "APPENDIX") end the paragraph before them, and the annexure becomes an unnumbered part.
- **Margin letters glued to a number** ("B 62.") are stripped, so the paragraph start is found.

Any paragraph still over 10,000 words is reported as a warning, so what's left stays visible.

**Paragraph ids stay stable.** `SPLITTER_VERSION` is now 2, so every judgment is re-split. But the stage rewrites a judgment's paragraphs only when they actually changed. Rewriting gives new ids, which makes the references stage redo the judgment and would break eval labels that point at ids (#16). Embeddings are keyed by text, so only changed paragraphs are re-embedded.

## Alternatives considered

- **Restart numbering at every author line.** Judges' names appear in running headers on every page, and in front of quoted lists. This splits most large judgments wrongly.
- **Require a restart from the same numbering style as the main opinion.** Tried: it removes some quoted "(1)" lists, but it lost a real concurrence (Banumathi, J. in 2017 INSC 448) and fixed none of the remaining giants.
- **Continue the numbering across opinions** (Bhushan, J.'s para 1 becomes para 447). Keeps labels unique, but the citation no longer matches the printed judgment, which defeats the point of ADR-0007.
- **An LLM to segment opinions.** Same objections as in ADR-0007: cost per run, not reproducible, and a model in front of what the verifier relies on.

## Consequences

- The landmark multi-opinion judgments now split into their opinions with the right authors: Aadhaar (Sikri / Bhushan / Chandrachud), NJAC (5 opinions incl. Order of the Court), Navtej Johar, Sabarimala, Puttaswamy (privacy and Aadhaar) and others.
- Not every giant paragraph is fixed. The remaining ones are mostly single-opinion judgments where the sequence follower stays stuck in a quote (a separate follow-up) and reports with long tables. They are logged as warnings.
- Detection is heuristic. Known imperfect case: 2015 INSC 323, where the second judge's "1." is printed before her name. Its largest paragraph drops from 13,761 words to 7,577, but her opinion isn't separated.
- Code that looks up a paragraph by label must also give the opinion. The `(judgment_id, opinion, label)` index replaces `(judgment_id, label)`.
