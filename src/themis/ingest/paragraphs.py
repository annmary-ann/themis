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

A judgment can hold several opinions (a concurrence, a dissent, an "Order of the
Court"), each numbered from 1. See ``find_opinions`` for how they are found (ADR-0013).
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Literal

SPLITTER_VERSION = "3"

Kind = Literal["preamble", "numbered", "unnumbered"]

# Single letters A-H on their own line: the report's margin line markers.
_MARGIN_LETTER = re.compile(r"^[A-H]$")
# A margin letter that OCR glued to the start of a paragraph: "B 62. The appellant ..."
_MARGIN_PREFIX = re.compile(r"^[A-H]\s+(?=\(?\d{1,3}[.)]\s)")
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
# An opinion's author line, tolerating OCR noise: "INDU MALHOTRA, J.", "R. F. NARIMAN, .J.",
# "KURIAN,· J.:", "[A. K. SIKRI, J.]", "DR. D. Y. CHANDRACHUD, J.", "R. F. NARIMAN, J.
# (Concurring)". Names are in capitals, which running text never uses for judges.
_AUTHOR_NAME = r"(?:DR\.\s*)?[A-Z][A-Z.'’·\- ]{1,60}?"  # noqa: RUF001
_AUTHOR_TITLE = r",\s*[.·]?\s*(?P<title>J|CJI|C\.\s?J)\s*\.?"
_AUTHOR_LINE = re.compile(
    # A margin letter or "Per" can stick to the front: "G AMITAVA ROY, J.", "Per S. A. BOBDE, J."
    r"^\[?\s*(?:[A-H]\s+|PER\s+|Per\s*)?(?P<name>"
    + _AUTHOR_NAME
    + r")\s*"
    + _AUTHOR_TITLE
    + r"\s*[:\]]?\s*"
    r"(?:\((?i:concurring|dissenting|partly[a-z ]*|majority)\))?\s*$"
)
# The same name opening a line of text: "R. F. NARIMAN, J. Having perused ..." or
# "DR. D. Y. CHANDRACHUD, J. 1. While setting down ...". Split into two lines.
_AUTHOR_PREFIX = re.compile(
    r"^(?P<author>" + _AUTHOR_NAME + r",\s*(?:J|CJI)\.(?:\s*\((?i:concurring|dissenting)\))?)"
    r"\s+(?P<rest>[A-Z0-9“\"].*)$"
)
# Newer judgments (2022 on) give the author in mixed case on a line of its own:
# "J.B. Pardiwala, J.", "Dr Dhananjaya Y Chandrachud, CJI". Whole lines only, since running
# text mentions judges this way all the time ("as Bhagwati, J. observed").
_AUTHOR_LINE_MIXED = re.compile(
    r"^(?P<name>(?:Dr\.?\s*)?(?:[A-Z]\.?\s?){0,4}[A-Z][a-z]+"
    r"(?:[ -](?:[A-Z]\.?\s?)*[A-Z][a-z]+){0,3})"
    r"\s*,\s*(?P<title>J|CJI)\.?\s*:?$"
)
_ORDER_OF_COURT = re.compile(r"^ORDER\s+OF\s+THE\s+COURT\s*:?$", re.IGNORECASE)
# Appended material ends the paragraph it would otherwise be glued to.
_ANNEXURE = re.compile(r"^(?:ANNEXURES?|APPENDIX|APPENDICES)\b[^a-z]{0,30}$")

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
# A new opinion's "1." must come within this many lines of its author line (room for a
# table of contents, which long opinions have).
OPINION_WINDOW = 80
# A new opinion needs this many numbered paragraphs. Fewer is usually a numbered list a
# judge quotes right after their own name appears in a running header. (An "Order of the
# Court" is short by nature and only needs to be usable.)
OPINION_MIN_PARAGRAPHS = 5
# Paragraphs longer than this are reported: almost always a split that went wrong.
LONG_PARAGRAPH_WORDS = 10_000
# How many times a sequence may be re-read from a restart (see _resumed).
MAX_RESTARTS = 3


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
    opinion: int = 1  # which opinion of the judgment, 1-based
    # Who wrote it ("R. F. Nariman, J.", "Order of the Court", or "Opinion 2" when no
    # author line was found). Set only when the judgment has more than one opinion.
    opinion_label: str | None = None


@dataclass(slots=True)
class SplitResult:
    paragraphs: list[Paragraph]
    method: Literal["numbered", "fallback"]
    max_number: int
    warnings: list[str] = field(default_factory=list)
    opinion_count: int = 1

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
    # Candidate positions where a quoted block opened with the number right after one
    # already accepted (real 14, list 15..44, then 15 again): the place to try the
    # other reading, that the list was the quote and this is the judgment resuming.
    restarts: list[int] = field(default_factory=list)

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


def _split_author_prefixes(lines: list[Line]) -> list[Line]:
    """Put an author's name that opens a line of text on its own line."""
    out: list[Line] = []
    for line in lines:
        match = _AUTHOR_PREFIX.match(line.text)
        if match and not _AUTHOR_LINE.match(line.text):
            out += [Line(match.group("author"), line.page), Line(match.group("rest"), line.page)]
        else:
            out.append(line)
    return out


def clean_pages(text: str) -> list[Line]:
    """Turn raw extracted text (pages joined by form feeds) into clean lines with page numbers."""
    per_page: list[list[str]] = []
    for raw in text.split("\f"):
        lines = [ln.strip() for ln in raw.replace("\r", "").split("\n")]
        lines = [ln for ln in lines if ln and not (_MARGIN_LETTER.match(ln) or _HEADING.match(ln))]
        lines = [_MARGIN_PREFIX.sub("", ln) for ln in lines]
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


def _follow(
    candidates: list[tuple[int, int]], first: int, prefix: Sequence | None = None
) -> Sequence:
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

    With ``prefix``, the numbering continues from that sequence's last paragraph instead
    of starting over, ``candidates[first]`` being the next one (see ``choose_sequence``).
    """
    if prefix is None:
        starts = [candidates[first]]
        gaps: list[int] = list(range(1, candidates[first][1]))  # e.g. a lost "1."
    else:
        starts = [*prefix.starts, candidates[first]]
        gaps = list(prefix.gaps)
    expected = candidates[first][1] + 1
    in_quote = False
    previous = candidates[first][1]
    pending: list[tuple[int, int]] = []  # a possible resumption inside a quote
    restarts: list[int] = []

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
                if any(n == number - 1 for _, n in starts):
                    restarts.append(position)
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
    return Sequence(starts, gaps, restarts)


def _resumed(candidates: list[tuple[int, int]], sequence: Sequence) -> Sequence:
    """Try reading each restart as the judgment resuming after a numbered list.

    A list inside a paragraph can carry on its numbering by coincidence (para 14 lists
    exhibits "15. Inquest report ... 44. Medical report", then the real para 15 follows),
    and ``_follow`` then takes the real 15, 16, ... for a quote and never gets out. The
    other reading keeps the paragraphs before the restart and follows on from there. It
    replaces the first one only if it explains more numbers AND reaches further into the
    text: a short judgment quoting a long document would otherwise lose to the quote.
    """
    best = sequence
    for _ in range(MAX_RESTARTS):
        improved = None
        for position in best.restarts:
            number = candidates[position][1]
            kept = [s for s in best.starts if s[1] < number and s[0] < candidates[position][0]]
            if not kept or kept[-1][1] != number - 1:
                continue
            prefix = Sequence(kept, [g for g in best.gaps if g < number])
            other = _follow(candidates, position, prefix)
            better = other.score > best.score and other.starts[-1][0] > best.starts[-1][0]
            if better and (improved is None or other.score > improved.score):
                improved = other
        if improved is None:
            break
        best = improved
    return best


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
    return _resumed(candidates, best) if best.restarts else best


def best_sequence(
    lines: list[Line], body_start: int = 0, end: int | None = None
) -> tuple[Sequence, list[tuple[int, int]]]:
    """Try each numbering style and keep the one that explains the judgment best.

    Only lines from ``body_start`` up to ``end`` are considered, so a headnote's own
    numbered holdings (or another opinion's paragraphs) can't be mistaken for these.
    """
    stop = len(lines) if end is None else end
    options = []
    for pattern in (_DOT_START, _PAREN_START):
        candidates = [c for c in paragraph_candidates(lines, pattern) if body_start <= c[0] < stop]
        options.append((choose_sequence(candidates), candidates))
    return max(options, key=lambda option: option[0].score)


def _sequence_opening_within(lines: list[Line], begin: int, window: int) -> Sequence:
    """The best numbering that starts at a "1" within ``window`` lines of ``begin``."""
    best = Sequence([], [])
    for pattern in (_DOT_START, _PAREN_START):
        candidates = [c for c in paragraph_candidates(lines, pattern) if c[0] >= begin]
        for first, (index, number) in enumerate(candidates):
            if index > begin + window:
                break
            if number == 1:
                found = _follow(candidates, first)
                if found.score > best.score:
                    best = found
    return best


# ---------- opinions ----------


@dataclass(frozen=True, slots=True)
class Opinion:
    start: int  # first line of the opinion's text (after its author line)
    end: int  # one past its last line
    author: str | None


def display_author(line: str) -> str | None:
    """'R. F. NARIMAN, .J.' -> 'R. F. Nariman, J.'; 'ORDER OF THE COURT' -> 'Order of the Court'."""
    if _ORDER_OF_COURT.match(line):
        return "Order of the Court"
    match = _AUTHOR_LINE.match(line) or _AUTHOR_LINE_MIXED.match(line)
    if not match:
        return None
    name = re.sub(r"[·\[\]]", " ", match.group("name"))
    words = []
    for word in name.split():
        initials = re.fullmatch(r"(?:[A-Z]\.)+", word)
        words.append(word if initials else word.capitalize())
    title = "J." if match.group("title") == "J" else "CJI"
    return f"{' '.join(words)}, {title}"


def _author_key(author: str | None) -> str:
    """The surname, to tell one judge's repeated name from a new judge: "Sikri"."""
    if not author:
        return ""
    name = author.rsplit(",", 1)[0].split()
    return re.sub(r"[^a-z]", "", name[-1].lower()) if name else ""


def _numbering_continues(
    lines: list[Line], before: Sequence, after: int, following: Sequence
) -> bool:
    """Whether the previous opinion's numbering carries on after line ``after``.

    When an opinion really ends, its numbers stop. If its next ``RESUME_RUN`` numbers
    still turn up later, in order, as lines that aren't the new opinion's own paragraphs,
    the "new opinion" was a quoted list inside the old one. Gaps in the new numbering are
    normally lost paragraph starts, but a gap that lands exactly on the old opinion's next
    number ("1. 2. 3." then "5." after paragraph 4) is the old numbering resuming, so
    only the paragraphs before it count as the new opinion's own.
    """
    last = before.starts[-1][1]
    own: set[int] = set()
    previous = None
    for index, number in following.starts:
        if previous is not None and number != previous + 1 and number == last + 1:
            break
        own.add(index)
        previous = number
    for pattern in (_DOT_START, _PAREN_START):
        wanted = last + 1
        for index, number in paragraph_candidates(lines, pattern):
            if index > after and index not in own and number == wanted:
                wanted += 1
                if wanted > last + RESUME_RUN:
                    return True
    return False


def find_opinions(lines: list[Line], body_start: int, main_author: str | None) -> list[Opinion]:
    """Split the body into opinions, each numbered from 1.

    A new opinion starts at an author line ("INDU MALHOTRA, J.", "ORDER OF THE COURT")
    followed within ``OPINION_WINDOW`` lines by numbering that restarts at 1 and is usable
    on its own, provided the opinion before it is usable too. A restart without an author
    line is a quoted list, a statute or a table, and stays where it is. The author is the
    last author line before the new "1.", so a closing signature ("[A. K. SIKRI, J.]")
    right before the next judge's name doesn't name the wrong opinion.
    """
    starts: list[tuple[int, str | None]] = [(body_start, main_author)]
    i = body_start
    while i < len(lines):
        author = display_author(lines[i].text)
        if author is None:
            i += 1
            continue
        if _author_key(author) == _author_key(starts[-1][1]):
            i += 1  # the current opinion's own author again (a running header)
            continue
        following = _sequence_opening_within(lines, i + 1, OPINION_WINDOW)
        enough = (
            _is_usable(following)
            if author == "Order of the Court"
            else len(following.starts) >= OPINION_MIN_PARAGRAPHS
        )
        if not enough:
            if starts[-1][1] is None and lines[i].text.lstrip().startswith("["):
                # "[A. K. SIKRI, J.]" with no restart after it is a running header: it
                # names the opinion it sits in, so later copies are skipped as its own.
                starts[-1] = (starts[-1][0], author)
            i += 1
            continue
        first_line = following.starts[0][0]
        before, _ = best_sequence(lines, starts[-1][0], i)
        if not _is_usable(before):
            # Nothing numbered yet: this names the current opinion rather than ending it.
            if starts[-1][1] is None:
                starts[-1] = (starts[-1][0], author)
            i += 1
            continue
        if _numbering_continues(lines, before, first_line, following):
            i += 1
            continue
        named = [display_author(lines[k].text) for k in range(i, first_line)]
        label = [a for a in named if a][-1]
        if _author_key(label) == _author_key(starts[-1][1]):
            i += 1  # the same judge again, e.g. a signature before their own next part
            continue
        starts.append((i + 1, label))
        i = first_line
    ends = [start - 1 for start, _ in starts[1:]] + [len(lines)]
    return [Opinion(s, e, a) for (s, a), e in zip(starts, ends, strict=True)]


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
    """Group lines into blocks of roughly ``limit`` characters, breaking after a sentence
    (or anywhere, past eight times the limit: tables and lists may never end one)."""
    blocks: list[list[Line]] = []
    current: list[Line] = []
    size = 0
    for line in lines:
        current.append(line)
        size += len(line.text) + 1
        sentence_end = line.text.rstrip().endswith((".", ":", ";", "?", "”", '"'))
        if size >= limit * 8 or (size >= limit and sentence_end):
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


def _body_start(lines: list[Line]) -> tuple[int, str | None]:
    """Index of the first line of the judgment proper, after the reporter's headnote,
    and the authoring judge if named there.

    The reports introduce it with "The Judgment of the Court was delivered by" or "The
    following Order of the Court was passed:". Without that line, everything is body.
    """
    for i, line in enumerate(lines):
        if _BODY_INTRO.match(line.text):
            after = i + 1
            # The authoring judge's name usually follows on its own line: "NAGARATHNA, J."
            if after < len(lines) and (
                _JUDGE_LINE.match(lines[after].text) or _AUTHOR_LINE_MIXED.match(lines[after].text)
            ):
                return after + 1, display_author(lines[after].text)
            return after, None
    return 0, None


def split_judgment(text: str) -> SplitResult:
    """Clean a judgment's extracted text and split it into paragraphs."""
    lines = _split_author_prefixes(_trim_editorial_tail(clean_pages(text)))
    warnings: list[str] = []
    body_start, main_author = _body_start(lines)
    opinions = find_opinions(lines, body_start, main_author)
    sequence, candidates = best_sequence(lines, body_start, opinions[0].end)
    last_number = sequence.starts[-1][1] if sequence.starts else 0

    # (kind, number, label, opinion index, lines)
    groups: list[tuple[Kind, int | None, str | None, int, list[Line]]] = []
    if _is_usable(sequence):
        method: Literal["numbered", "fallback"] = "numbered"
        first_line = sequence.starts[0][0]
        # Headnote and counsel are preamble. Text between the judge's name and the first
        # numbered paragraph is the judgment's own unnumbered opening ("Leave granted.").
        preamble_end = body_start if 0 < body_start <= first_line else first_line
        groups += [("preamble", None, None, 0, block) for block in _chunk(lines[:preamble_end])]
        for index, opinion in enumerate(opinions):
            if index:
                sequence, candidates = best_sequence(lines, opinion.start, opinion.end)
            begin = preamble_end if index == 0 else opinion.start
            groups += _assemble(lines, begin, opinion.end, sequence, index, warnings)
            where = f" ({opinion.author or f'opinion {index + 1}'})" if len(opinions) > 1 else ""
            found = _sequence_warnings(begin, sequence, candidates)
            warnings += [w + where for w in found]
    else:
        method = "fallback"
        opinions = opinions[:1]
        warnings.append("no usable paragraph numbering; split by size")
        groups += [("preamble", None, None, 0, block) for block in _chunk(lines[:body_start])]
        groups += [("unnumbered", None, None, 0, block) for block in _chunk(lines[body_start:])]

    multi = len(opinions) > 1
    paragraphs: list[Paragraph] = []
    offset = 0
    for kind, para_number, para_label, index, block in groups:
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
                opinion=index + 1,
                opinion_label=(opinions[index].author or f"Opinion {index + 1}") if multi else None,
            )
        )
        offset += len(body) + 2  # the blank line between paragraphs
    long = [
        f"{p.label or f'part {p.ordinal}'} ({len(p.text.split()):,} words)"
        for p in paragraphs
        if p.kind != "preamble" and len(p.text.split()) > LONG_PARAGRAPH_WORDS
    ]
    if long:
        warnings.append(f"paragraphs over {LONG_PARAGRAPH_WORDS:,} words: {', '.join(long)}")
    return SplitResult(
        paragraphs=paragraphs,
        method=method,
        max_number=last_number if method == "numbered" else 0,
        warnings=warnings,
        opinion_count=len(opinions),
    )


def _assemble(
    lines: list[Line],
    begin: int,
    end: int,
    sequence: Sequence,
    opinion: int,
    warnings: list[str],
) -> list[tuple[Kind, int | None, str | None, int, list[Line]]]:
    """One opinion's paragraphs: its unnumbered opening, then each numbered paragraph.

    An annexure heading ends the paragraph it appears in; what follows, up to the next
    numbered paragraph, becomes unnumbered parts rather than more of that paragraph.
    """
    first_line = sequence.starts[0][0]
    out: list[tuple[Kind, int | None, str | None, int, list[Line]]] = [
        ("unnumbered", None, None, opinion, block) for block in _chunk(lines[begin:first_line])
    ]
    ends = [line for line, _ in sequence.starts[1:]] + [end]
    for (start, number), stop in zip(sequence.starts, ends, strict=True):
        block = lines[start:stop]
        cut = next((k for k in range(1, len(block)) if _ANNEXURE.match(block[k].text)), None)
        if _words(block[:cut]) > LONG_PARAGRAPH_WORDS:
            cut = _overflow_cut(block[:cut])
            warnings.append(
                f"paragraph {number} ran to {_words(block):,} words; kept {_words(block[:cut]):,}, "
                "the rest is unnumbered"
            )
        for label, part in _sub_paragraphs(number, block[:cut]):
            out.append(("numbered", number, label, opinion, part))
        if cut is not None:
            out += [("unnumbered", None, None, opinion, b) for b in _chunk(block[cut:])]
    return out


def _words(block: list[Line]) -> int:
    return sum(len(line.text.split()) for line in block)


def _overflow_cut(block: list[Line]) -> int:
    """Where a numbered paragraph that ran past ``LONG_PARAGRAPH_WORDS`` really ends.

    No real paragraph is that long: the numbering was lost (a table of contents, a long
    appendix, a later opinion with numbering of its own, a quote it never left). The
    paragraph keeps its text up to the next line that looks like any paragraph start,
    or just its first chunk if there is none within the limit; the rest becomes unnumbered
    parts, so nothing is cited under a number it doesn't have.
    """
    first_chunk = len(_chunk(block)[0])
    for k in range(1, len(block)):
        text = block[k].text
        if _DOT_START.match(text) or _PAREN_START.match(text):
            return k if _words(block[:k]) <= LONG_PARAGRAPH_WORDS else first_chunk
    return first_chunk


def _sequence_warnings(
    begin: int, sequence: Sequence, candidates: list[tuple[int, int]]
) -> list[str]:
    warnings = []
    opening = sequence.starts[0][0] > begin
    gaps = [n for n in sequence.gaps if not (n == 1 and opening)]
    if gaps:
        warnings.append(f"paragraph numbers not found: {gaps}")
    last_line, last_number = sequence.starts[-1]
    later = [n for i, n in candidates if i > last_line and n > last_number]
    if len(later) >= RESUME_RUN:
        warnings.append(
            f"numbering stops at {last_number} but {len(later)} later lines look like "
            f"paragraphs up to {max(later)}"
        )
    return warnings


def citation_anchor(title: str, paragraph: Paragraph, neutral_citation: str | None = None) -> str:
    """Human-readable pointer to a paragraph, e.g. "[A v. B, 2022 INSC 300, para 12]"."""
    name = re.sub(r"\s+versus\s+", " v. ", title.strip(), flags=re.IGNORECASE)
    if paragraph.kind == "numbered":
        where = f"para {paragraph.label}"
    elif paragraph.kind == "preamble":
        where = f"headnote, part {paragraph.ordinal}"
    else:
        where = f"part {paragraph.ordinal}"
    if paragraph.opinion_label and paragraph.kind != "preamble":
        # Each opinion numbers from 1, so "para 12" alone is ambiguous.
        where = f"{where}, {paragraph.opinion_label}"
    parts = [name, neutral_citation, where] if neutral_citation else [name, where]
    return "[" + ", ".join(parts) + "]"
