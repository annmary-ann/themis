# ADR-0007: Split judgments on their own paragraph numbers, telling quoted numbering apart

- **Status:** Accepted
- **Date:** 2026-11-19

## Context

Paragraphs are the unit of the whole system: retrieval returns them, answers cite them, and the verifier checks them (ADR-0004). A citation such as "para 7" is only trustworthy if paragraph 7 in Themis is paragraph 7 in the judgment. Splitting text into fixed-size chunks would make retrieval easy but citations meaningless.

The extracted text (ADR-0006) is harder to split than it looks. On the 2022 corpus:

- **Layout noise.** Margin line letters (A–H), running headers ("970 SUPREME COURT REPORTS [2022] 2 S.C.R."), running case titles, page numbers, hard line breaks, superscript ordinals split across lines ("7" / "th August"), and the reporter's closing note ("Devika Gujral Appeal allowed.").
- **Several numbering styles.** `12.`, `12.Text`, `1.0.` with sub-paragraphs `2.1.`, lettered parts `2a.`, `2b.`, and `(1)`.
- **Competing numbers.** The editorial headnote numbers its own holdings. Judgments quote numbered paragraphs from lower-court orders, complaints and other judgments, and those numbers run on their own: in *Narendra Kumar Baldota v. State of Karnataka* (2022), paragraph 6 quotes an order numbered 5, 6, 7, 8, 11 … 31 before the judgment's own paragraph 7. Dates (`07.04.2021`), holdings (`1.1`) and page references also look like numbers.
- **Unnumbered openings.** Many judgments start "Leave granted." with no number, then begin at 2.

## Decision

A pure, deterministic splitter (`themis.ingest.paragraphs`), with no model involved:

1. **Clean per page:** drop margin letters, report headers, bare page numbers near the page edges, standalone headings, and any line that repeats (ignoring digits) on at least a quarter of the pages. Rejoin split ordinals. Track the page of every line.
2. **Separate the headnote:** the reports introduce the judgment with "The Judgment of the Court was delivered by …". Everything up to the authoring judge's name is `preamble`, and only lines after it are paragraph candidates, so headnote numbering can never compete.
3. **Find the judgment's own sequence** for each numbering style and keep the best:
   - A number **below** the expected one opens a quoted block; a repeat of the last number doesn't.
   - Inside a quote, numbering resumes at the expected number when it isn't simply the quote's next step (31 → 7), or at a run of three consecutive numbers (… 6 → 7, 8, 9).
   - Small forward gaps (up to 2) are bridged and recorded, but only after checking a few lines ahead for the exact expected number, since a quoted "8." often sits just before the real "7.".
   - Every candidate "1", "2" or "3" is tried as the start; the longest sequence with the fewest gaps wins.
4. **Assemble:** text before the first number is an `unnumbered` opening; each number becomes a `numbered` paragraph, split further at its own sub-paragraphs (`2.1`, `2b`), each with a citation label. Judgments with no usable numbering (at least 3 paragraphs, or 2 with no gaps) fall back to roughly 1,200-character `unnumbered` parts.
5. **Report doubts instead of hiding them:** gaps and numbering that stops early are recorded as warnings per judgment.

Results are stored per judgment with the text's SHA-256 and a `SPLITTER_VERSION`, so a judgment is re-split only when its text or the rules change.

## Alternatives considered

- **Fixed-size chunks.** Simple, but a chunk can't be cited as "para 7", which defeats the product.
- **First "1." then each next number.** The obvious approach; on 2022 it stalls on quoted numbering and headnotes in a large share of judgments.
- **An LLM to segment judgments.** Slow and costly for ~8,000 judgments per run, not reproducible, and it would put a model in front of the very thing the verifier relies on.

## Consequences

On all 1,017 judgments from 2022 (24 s):

| | Judgments |
|---|---|
| Split on the judgment's own numbering | 1,010 |
| No warnings | 932 (91.6%) |
| A number genuinely missing from the text (recorded) | 69 |
| Numbering stops early (recorded) | 11 |
| No numbering (size-based parts) | 7 |

Ten real judgments covering every pattern above are golden tests, and each rule has its own unit test.

Known limitations: page footnotes ("1 'IPC', for short.") stay inside the paragraph text; a quote that happens to continue the judgment's own numbering for three or more consecutive numbers would be mistaken for it; the warnings show where to look.
