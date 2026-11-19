"""Stage 3 of the pipeline: clean extracted text and split it into citable paragraphs.

The judgment's own paragraph numbers are the unit of citation. This module is pure
(no database), so the cleaning and splitting rules can be tested in isolation.

Text arrives as pages joined by form feeds (see ``themis.ingest.text``). Pages from
the Supreme Court Reports carry layout artefacts that are removed here: margin line
letters (A-H), running headers and titles, and bare page numbers.

Numbering styles seen in the corpus, all handled:

- ``12. Text`` and ``12.Text`` (most judgments)
- ``1.0. Text`` with sub-paragraphs ``2.1. Text``, ``2.2. Text``
- ``(1) Text`` (common in short orders)

Judgments also quote numbered paragraphs from other documents, whose numbers run on
their own. See ``_follow`` for how the judgment's own sequence is told apart.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

SPLITTER_VERSION = "1"

Kind = Literal["preamble", "numbered", "unnumbered"]

# Single letters A-H on their own line: the report's margin line markers.
_MARGIN_LETTER = re.compile(r"^[A-H]$")
# "970 SUPREME COURT REPORTS [2022] 2 S.C.R." and "[2022] 2 S.C.R. 969 969".
_REPORT_HEADER = re.compile(
    r"^(?:\d+\s+)?SUPREME\s+COURT\s+REPORTS\b.*$|^\[\d{4}\]\s+.*S\.\s?C\.\s?R\.(?:\s+\d+){0,2}$",
    re.IGNORECASE,
)
_PAGE_NUMBER = re.compile(r"^\d{1,4}$")
_ORDINAL_SUFFIX = re.compile(r"^(st|nd|rd|th)\b")
# Paragraph starts: "12.", "1.0." and "2a." (a lettered first part). "1.1 Text" (a
# headnote holding) and "07.04.2021" (a date) don't match.
# What may follow the number: a space, a capital, or an opening quote or bracket.
# Judgments use typographic opening quotes (left double and left single quotation marks).
_AFTER_NUMBER = r"(?=\s|[A-Z“‘\"'(\[])"  # noqa: RUF001
_DOT_START = re.compile(r"^(\d{1,3})(?:\.0|[a-z])?\." + _AFTER_NUMBER)
_PAREN_START = re.compile(r"^\((\d{1,3})\)" + _AFTER_NUMBER)
# Sub-paragraphs: "2.1." / "2.1" and "2b.".
_SUB_START = re.compile(r"^(\d{1,3})(?:\.(\d{1,2})\.?|([a-z])\.)" + _AFTER_NUMBER)
_ASSISTED_BY = re.compile(r"^\(Assisted by\b", re.IGNORECASE)
# The reporter's closing line: editors' names, the case type, the outcome.
# e.g. "Devika Gujral Appeal allowed.", "Nidhi Jain and Amarendra Kumar Appeals partly allowed."
_OUTCOME_LINE = re.compile(
    r"^(?:(?:[A-Z][A-Za-z.]*,?|and)\s+){1,9}"
    r"(?:Appeals?|Petitions?|Writ|Review|Transfer|Contempt|Cases?|Matters?|Applications?|"
    r"Reference|Suo|Civil|Criminal|Special|Curative|Original|Election)\b.{0,60}?"
    r"\b(?:allowed|dismissed|disposed\s+of|disposed\s+off|answered|closed|withdrawn)\.?$"
)
# How many lines from the end to search for the reporter's closing line.
TAIL_LINES = 12
# Standalone headings that aren't part of any paragraph's text.
_HEADING = re.compile(r"^(?:ORDER|JUDGMENT|J\s?U\s?D\s?G\s?M\s?E\s?N\s?T|O\s?R\s?D\s?E\s?R)$")
_DIGITS = re.compile(r"\d+")
# The reporter's line introducing the judgment or order itself, after the headnote.
_BODY_INTRO = re.compile(
    r"^(?:the\s+)?(?:following\s+)?(?:judgment|order)s?\s+of\s+the\s+court\s+(?:was|were)\s+"
    r"(?:delivered|passed)",
    re.IGNORECASE,
)
# The authoring judge on their own line after that: "V. RAMASUBRAMANIAN, J.", "N.V. RAMANA, CJI."
_JUDGE_LINE = re.compile(r"^[A-Z][A-Z .,'-]{2,80},\s*(?:J|CJI|C\.\s?J\.?)\.?$")

# Lines repeated on at least this share of pages (and 3+ pages) are running titles.
REPEATED_LINE_SHARE = 0.25
# Paragraph size used for preambles and for judgments without usable numbering.
CHUNK_CHARS = 1200
# How far numbering may jump forward when a paragraph start was lost in extraction.
MAX_GAP = 2
# Inside a quoted block, this many consecutive numbers from the expected one mean the
# judgment's own numbering has resumed.
RESUME_RUN = 3
# Before accepting a skip in numbering, look this many candidates ahead for the exact
# expected number (a quoted "8." often sits just before the real "7.").
LOOKAHEAD = 3


@dataclass(frozen=True, slots=True)
class Line:
    text: str
    page: int  # 1-based


@dataclass(frozen=True, slots=True)
class Paragraph:
    ordinal: int  # position in the judgment, 1-based
    kind: Kind
    number: int | None  # the judgment's own paragraph number (numbered paragraphs only)
    label: str | None  # how to cite it: "12", or "2.1" for a sub-paragraph
    text: str
    page_start: int
    page_end: int
    char_start: int  # offsets into SplitResult.text
    char_end: int


@dataclass(slots=True)
class SplitResult:
    paragraphs: list[Paragraph]
    method: Literal["numbered", "fallback"]
    max_number: int
    warnings: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        """The cleaned judgment: paragraphs separated by blank lines."""
        return "\n\n".join(p.text for p in self.paragraphs)

    @property
    def numbered_count(self) -> int:
        return sum(1 for p in self.paragraphs if p.kind == "numbered")


@dataclass(frozen=True, slots=True)
class Sequence:
    """The judgment's own numbering: where each paragraph starts, and any gaps."""

    starts: list[tuple[int, int]]  # (line index, paragraph number)
    gaps: list[int]  # numbers that never appeared as a paragraph start

    @property
    def score(self) -> tuple[int, int]:
        return (len(self.starts), -len(self.gaps))


# ---------- cleaning ----------


def _join_ordinals(lines: list[str]) -> list[str]:
    """Rejoin superscript ordinals that extraction split: "7" / "th August" -> "7th August"."""
    out: list[str] = []
    for line in lines:
        if out and _ORDINAL_SUFFIX.match(line) and re.search(r"(^|\s)\d{1,2}$", out[-1]):
            out[-1] = out[-1] + line
        else:
            out.append(line)
    return out


def _drop_page_furniture(lines: list[str]) -> list[str]:
    """Remove report headers anywhere, and bare page numbers near the top or bottom."""
    kept = [line for line in lines if not _REPORT_HEADER.match(line)]
    edge = 3
    return [
        line
        for i, line in enumerate(kept)
        if not (_PAGE_NUMBER.match(line) and (i < edge or i >= len(kept) - edge))
    ]


def _normalise_for_repeat(line: str) -> str:
    return _DIGITS.sub("#", line.casefold()).strip()


def clean_pages(text: str) -> list[Line]:
    """Turn raw extracted text (pages joined by form feeds) into clean lines with page numbers."""
    per_page: list[list[str]] = []
    for raw in text.split("\f"):
        lines = [ln.strip() for ln in raw.replace("\r", "").split("\n")]
        lines = [ln for ln in lines if ln and not (_MARGIN_LETTER.match(ln) or _HEADING.match(ln))]
        per_page.append(_drop_page_furniture(_join_ordinals(lines)))

    # Running titles: the same line (ignoring digits) on many pages.
    page_counts: Counter[str] = Counter()
    for page in per_page:
        page_counts.update({_normalise_for_repeat(ln) for ln in page})
    threshold = max(3, int(len(per_page) * REPEATED_LINE_SHARE))
    repeated = {key for key, n in page_counts.items() if n >= threshold and len(key) > 3}

    return [
        Line(text=ln, page=page_no)
        for page_no, page in enumerate(per_page, start=1)
        for ln in page
        if _normalise_for_repeat(ln) not in repeated
    ]


def _trim_editorial_tail(lines: list[Line]) -> list[Line]:
    """Drop the reporter's closing note and anything after it.

    The note is "Devika Gujral Appeal allowed." (editor, case type, outcome), sometimes
    followed by "(Assisted by: ...)" and stray footnotes. It's searched for only in the
    last few lines, so a quoted outcome earlier in the judgment is never touched.
    """
    start = max(0, len(lines) - TAIL_LINES)
    for i in range(start, len(lines)):
        text = lines[i].text
        if _ASSISTED_BY.match(text) or (len(text) < 100 and _OUTCOME_LINE.match(text)):
            return lines[:i]
    return lines


# ---------- finding the real paragraph sequence ----------


def paragraph_candidates(lines: list[Line], pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """(line index, paragraph number) for every line that looks like a paragraph start."""
    found: list[tuple[int, int]] = []
    for i, line in enumerate(lines):
        match = pattern.match(line.text)
        if match:
            found.append((i, int(match.group(1))))
    return found


def _expected_soon(candidates: list[tuple[int, int]], position: int, expected: int) -> bool:
    """Whether the exact expected number appears within the next few candidates."""
    ahead = candidates[position + 1 : position + 1 + LOOKAHEAD]
    return any(number == expected for _, number in ahead)


def _follow(candidates: list[tuple[int, int]], first: int) -> Sequence:
    """Follow the numbering from ``candidates[first]`` to the end.

    Judgments quote numbered paragraphs from other documents, and those numbers run on
    their own (e.g. real 6, then quoted 5, 6, 7, 8, 11 ... 31, then real 7). A number
    below the expected one opens a quoted block; a repeat of the last number doesn't.
    Inside a quoted block, the judgment's own numbering resumes at either:

    - the expected number, when it isn't simply the quoted run's next step
      (31 -> 7, or 5 -> 27), or
    - a run of ``RESUME_RUN`` consecutive numbers starting within ``MAX_GAP`` of the
      expected one (6 -> 7, 8, 9).

    Numbering may skip up to ``MAX_GAP`` numbers whose starts were lost in extraction;
    those are recorded as gaps.
    """
    starts = [candidates[first]]
    gaps: list[int] = list(range(1, candidates[first][1]))  # e.g. a lost "1."
    expected = candidates[first][1] + 1
    in_quote = False
    previous = candidates[first][1]
    pending: list[tuple[int, int]] = []  # a possible resumption inside a quote

    def accept(run: list[tuple[int, int]]) -> None:
        nonlocal expected
        gaps.extend(range(expected, run[0][1]))
        starts.extend(run)
        expected = run[-1][1] + 1

    for position in range(first + 1, len(candidates)):
        index, number = candidates[position]
        in_reach = expected <= number <= expected + MAX_GAP
        if not in_quote:
            if in_reach and number > expected and _expected_soon(candidates, position, expected):
                pass  # a quoted number just before the real one; skip it
            elif in_reach:
                accept([(index, number)])
            elif number < expected - 1:
                in_quote = True
        elif pending and number == pending[-1][1] + 1:
            pending.append((index, number))
            if len(pending) >= RESUME_RUN:
                accept(pending)
                in_quote, pending = False, []
        elif number == expected and previous != expected - 1:
            accept([(index, number)])
            in_quote, pending = False, []
        elif in_reach:
            pending = [(index, number)]
        else:
            pending = []
        previous = number
    return Sequence(starts, gaps)


def choose_sequence(candidates: list[tuple[int, int]]) -> Sequence:
    """The best numbering 1..N, trying every candidate numbered 1 to 1 + MAX_GAP as the start.

    Headnotes sometimes number their holdings 1, 2, 3 too, so the judgment's own
    numbering is whichever start gives the longest sequence with the fewest gaps. Starting
    above 1 covers judgments whose first paragraph number was lost in extraction.
    """
    best = Sequence([], [])
    for first, (_, number) in enumerate(candidates):
        if number <= 1 + MAX_GAP:
            found = _follow(candidates, first)
            if found.score > best.score:
                best = found
    return best


def best_sequence(lines: list[Line], body_start: int = 0) -> tuple[Sequence, list[tuple[int, int]]]:
    """Try each numbering style and keep the one that explains the judgment best.

    Only lines from ``body_start`` on are considered, so a headnote's own numbered
    holdings can't be mistaken for the judgment's paragraphs.
    """
    options = []
    for pattern in (_DOT_START, _PAREN_START):
        candidates = [c for c in paragraph_candidates(lines, pattern) if c[0] >= body_start]
        options.append((choose_sequence(candidates), candidates))
    return max(options, key=lambda option: option[0].score)


# ---------- assembling paragraphs ----------


def _reflow(lines: list[Line]) -> str:
    """Join hard-wrapped lines into running text, undoing end-of-line hyphenation."""
    text = ""
    for line in lines:
        if not text:
            text = line.text
        elif text.endswith("-") and line.text[:1].islower():
            text = text[:-1] + line.text
        else:
            text = f"{text} {line.text}"
    return re.sub(r"\s+", " ", text).strip()


def _chunk(lines: list[Line], limit: int = CHUNK_CHARS) -> list[list[Line]]:
    """Group lines into blocks of roughly ``limit`` characters, breaking after a sentence."""
    blocks: list[list[Line]] = []
    current: list[Line] = []
    size = 0
    for line in lines:
        current.append(line)
        size += len(line.text) + 1
        if size >= limit and line.text.rstrip().endswith((".", ":", ";", "?", "”", '"')):
            blocks.append(current)
            current, size = [], 0
    if current:
        blocks.append(current)
    return blocks


def _sub_paragraphs(number: int, block: list[Line]) -> list[tuple[str, list[Line]]]:
    """Split paragraph ``number`` at its own sub-paragraphs, if any.

    Two forms are recognised, each only in sequence: 2.1, 2.2, ... and 2a, 2b, ...
    A paragraph that opens as "2a." is labelled "2a" rather than "2".
    """
    first = _SUB_START.match(block[0].text)
    opens_lettered = bool(first and first.group(3) and int(first.group(1)) == number)
    last_minor = 0
    last_letter = first.group(3) if first and opens_lettered else ""
    cuts: list[tuple[int, str]] = []
    for i, line in enumerate(block[1:], start=1):
        match = _SUB_START.match(line.text)
        if not match or int(match.group(1)) != number:
            continue
        minor, letter = match.group(2), match.group(3)
        if minor and int(minor) == last_minor + 1:
            last_minor += 1
            cuts.append((i, f"{number}.{last_minor}"))
        elif letter and ord(letter) == ord(last_letter or "`") + 1:
            last_letter = letter
            cuts.append((i, f"{number}{letter}"))
    first_label = f"{number}{first.group(3)}" if first and opens_lettered else str(number)
    if not cuts:
        return [(first_label, block)]
    parts = [(first_label, block[: cuts[0][0]])]
    ends = [i for i, _ in cuts[1:]] + [len(block)]
    parts += [(label, block[begin:end]) for (begin, label), end in zip(cuts, ends, strict=True)]
    return parts


def _is_usable(sequence: Sequence) -> bool:
    """Enough numbering to trust: 3+ paragraphs, or 2 with nothing missing."""
    count = len(sequence.starts)
    return count >= 3 or (count == 2 and not sequence.gaps)


def _body_start(lines: list[Line]) -> int:
    """Index of the first line of the judgment proper, after the reporter's headnote.

    The reports introduce it with "The Judgment of the Court was delivered by" or "The
    following Order of the Court was passed:". Without that line, everything is body.
    """
    for i, line in enumerate(lines):
        if _BODY_INTRO.match(line.text):
            after = i + 1
            # The authoring judge's name usually follows on its own line: "NAGARATHNA, J."
            if after < len(lines) and _JUDGE_LINE.match(lines[after].text):
                after += 1
            return after
    return 0


def split_judgment(text: str) -> SplitResult:
    """Clean a judgment's extracted text and split it into paragraphs."""
    lines = _trim_editorial_tail(clean_pages(text))
    warnings: list[str] = []
    body_start = _body_start(lines)
    sequence, candidates = best_sequence(lines, body_start)
    last_number = sequence.starts[-1][1] if sequence.starts else 0

    groups: list[tuple[Kind, int | None, str | None, list[Line]]] = []
    if _is_usable(sequence):
        method: Literal["numbered", "fallback"] = "numbered"
        first_line = sequence.starts[0][0]
        # Headnote and counsel are preamble. Text between the judge's name and the first
        # numbered paragraph is the judgment's own unnumbered opening ("Leave granted.").
        preamble_end = body_start if 0 < body_start <= first_line else first_line
        opening = lines[preamble_end:first_line]
        groups += [("preamble", None, None, block) for block in _chunk(lines[:preamble_end])]
        groups += [("unnumbered", None, None, block) for block in _chunk(opening)]
        ends = [line for line, _ in sequence.starts[1:]] + [len(lines)]
        for (begin, number), end in zip(sequence.starts, ends, strict=True):
            for label, part in _sub_paragraphs(number, lines[begin:end]):
                groups.append(("numbered", number, label, part))
        gaps = [n for n in sequence.gaps if not (n == 1 and opening)]
        if gaps:
            warnings.append(f"paragraph numbers not found: {gaps}")
        later = [n for i, n in candidates if i > sequence.starts[-1][0] and n > last_number]
        if len(later) >= RESUME_RUN:
            warnings.append(
                f"numbering stops at {last_number} but {len(later)} later lines look like "
                f"paragraphs up to {max(later)}"
            )
    else:
        method = "fallback"
        warnings.append("no usable paragraph numbering; split by size")
        groups += [("preamble", None, None, block) for block in _chunk(lines[:body_start])]
        groups += [("unnumbered", None, None, block) for block in _chunk(lines[body_start:])]

    paragraphs: list[Paragraph] = []
    offset = 0
    for kind, para_number, para_label, block in groups:
        body = _reflow(block)
        if not body:
            continue
        paragraphs.append(
            Paragraph(
                ordinal=len(paragraphs) + 1,
                kind=kind,
                number=para_number,
                label=para_label,
                text=body,
                page_start=block[0].page,
                page_end=block[-1].page,
                char_start=offset,
                char_end=offset + len(body),
            )
        )
        offset += len(body) + 2  # the blank line between paragraphs
    return SplitResult(
        paragraphs=paragraphs,
        method=method,
        max_number=last_number if method == "numbered" else 0,
        warnings=warnings,
    )


def citation_anchor(title: str, paragraph: Paragraph, neutral_citation: str | None = None) -> str:
    """Human-readable pointer to a paragraph, e.g. "[A v. B, 2022 INSC 300, para 12]"."""
    name = re.sub(r"\s+versus\s+", " v. ", title.strip(), flags=re.IGNORECASE)
    if paragraph.kind == "numbered":
        where = f"para {paragraph.label}"
    elif paragraph.kind == "preamble":
        where = f"headnote, part {paragraph.ordinal}"
    else:
        where = f"part {paragraph.ordinal}"
    parts = [name, neutral_citation, where] if neutral_citation else [name, where]
    return "[" + ", ".join(parts) + "]"
