"""Find statute provisions and case citations in a judgment's paragraphs.

Pure functions, no database. ``extract_judgment`` takes every paragraph of one judgment
(headnote included, since that's often where a statute is first named) and works in
three steps:

1. **Context.** Statutes named in full ("the Arbitration and Conciliation Act, 1996")
   and the judgment's own shorthand ("(hereinafter 'the Act')", "(for short 'the 1996
   Act')") become aliases for this judgment.
2. **Mentions.** Provisions ("Sections 302 and 34 IPC", "Article 21", "Order VII Rule
   11 CPC") are found in each paragraph and their statute resolved through the registry
   and the aliases. A chain ("Section 302 read with Section 34 IPC") shares one statute;
   an article with no statute is the Constitution's, an Order/Rule the CPC's.
3. **Inference.** Many judgments never define "the Act": it's simply the statute they
   are about. If one statute has at least ``DOMINANT_SHARE`` of the judgment's
   explicitly named sections, "the Act"/"the Code" and bare sections resolve to it. A
   bare section just after a named one in the same paragraph takes that one's statute.

Every reference records how its statute was resolved (``Resolution``), so precision
can be measured per rule and filters can leave out inferred references.

Case citations ("(2014) 3 SCC 273", "AIR 1978 SC 597", "[2022] 11 S.C.R. 273") are
normalised so that SCR and neutral (INSC) citations can be linked to judgments in the
corpus.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from themis.references.statutes import BY_ID, Statute, lookup, name_key, slug, split_year

EXTRACTOR_VERSION = "1"

Resolution = Literal["named", "defined", "inherited", "default", "inferred", "unresolved"]
ProvisionKind = Literal["section", "article", "order_rule"]

# One statute must have this share of a judgment's named sections (and at least
# DOMINANT_MIN of them) to stand in for "the Act" and for bare sections.
DOMINANT_SHARE = 0.6
DOMINANT_MIN = 3
# A bare section takes the statute of a named one at most this many characters before it.
NEARBY_CHARS = 300

_YEAR = r"(?:1[89]\d\d|20\d\d)"
# A capitalised statute name ending in Act/Code/..., with an optional year:
# "Indian Penal Code, 1860", "Unlawful Activities (Prevention) Act, 1967".
# Capitalised words may end in a comma: "Micro, Small and Medium Enterprises ... Act".
_NAME_WORD = r"(?:[A-Z][\w.'’&/-]*,?|\([A-Z][\w\s&,.'-]{1,60}\)|of|and|the|for|in|on|to|&)"  # noqa: RUF001
_STATUTE_NAME = (
    r"(?:[A-Z][\w.'’&/-]*,?\s+(?:" + _NAME_WORD + r"\s+){0,14}?)?"  # noqa: RUF001
    r"(?:Act|Code|Constitution|Sanhita|Adhiniyam)(?:\s+of\s+India)?"
    r"(?:\s*,?\s*" + _YEAR + r"\b)?"
)
_STATUTE_NAME_RE = re.compile(_STATUTE_NAME)
_FULL_NAME = re.compile(r"\b(" + _STATUTE_NAME + r")")
# A definition right after a full name: (hereinafter referred to as "the Act"),
# (for short 'IPC'), (hereinafter, "the 1996 Act"), (in short, the Code).
_QUOTE_OPEN = "“\"‘'"  # noqa: RUF001
_QUOTE_CLOSE = "”\"’'"  # noqa: RUF001
_DEFINITION = re.compile(
    r"(" + _STATUTE_NAME + r")\s*\(\s*(?i:hereinafter|for\s+short|in\s+short|for\s+brevity|"
    r"for\s+the\s+sake\s+of\s+brevity|shortly|briefly|short)\b[^)" + _QUOTE_OPEN + r"]{0,40}?"
    r"(?:["
    + _QUOTE_OPEN
    + r"]\s*([^"
    + _QUOTE_CLOSE
    + _QUOTE_OPEN
    + r"]{1,40}?)\s*["
    + _QUOTE_CLOSE
    + r"]|(?:the\s+)?([A-Z][\w.&/ -]{0,30}?))\s*\)"
)
# Shorthand that only a definition or inference can resolve.
_GENERIC_ACT = {"act", "principalact", "parentact", "mainact"}
_GENERIC_CODE = {"code"}
_INFERABLE_CODES = {"crpc", "cpc", "ibc-2016"}

# "Section" needs a space before its number (a glued "Section145" is a footnote marker);
# the abbreviations don't ("Sec.20", "u/s.302").
_SECTION_WORD = r"(?:(?:[Ss]ections?|SECTIONS?)\s+|(?:[Ss]ecs?\.|Ss?\.|[uU]/[sS]\.?)\s*)"
_BRACKETS = r"(?:\s?\(\s?[0-9A-Za-z]{1,4}(?:-[A-Z])?\s?\))*"
_SECTION_NO = r"\d{1,4}(?:\s?-?[A-Z]{1,2}(?![A-Za-z]))?" + _BRACKETS
_LIST_SEP = r"\s*(?:,\s*(?:and|or)\s+|and\s*/\s*or|,|/|&|\band\b|\bor\b|\bto\b)\s*"
_SECTION_LIST = re.compile(
    r"\b" + _SECTION_WORD + r"(" + _SECTION_NO + r"(?:" + _LIST_SEP + _SECTION_NO + r")*)"
)
_ARTICLE_NO = r"\d{1,3}(?:-?[A-Z]{1,2}(?![A-Za-z]))?" + _BRACKETS
_ARTICLE_LIST = re.compile(
    r"\b(?:[Aa]rticles?|ARTICLES?|[Aa]rts?\.)\s*("
    + _ARTICLE_NO + r"(?:" + _LIST_SEP + _ARTICLE_NO + r")*)"
)  # fmt: skip
_ORDER_RULE = re.compile(
    r"\b(?:Order|O\.)\s*([IVXL]{1,7}|\d{1,2})\s*,?\s*(?:Rules?|R\.)\s*"
    r"(\d{1,3}[A-Z]?(?:\s?\(\s?\w{1,4}\s?\))*)"
)
_SPLIT_ITEMS = re.compile(_LIST_SEP)
_CHAIN_GAP = re.compile(
    r"^[\s,]*(?:read\s+with|r/w|r\.w\.|alongwith|along\s+with|with|and|&|/|or|and\s*/\s*or|to)"
    r"[\s,]*$",
    re.IGNORECASE,
)
_TAIL_START = re.compile(r"^[\s,/]*(?:of\s+|under\s+|in\s+)?(?:the\s+)?", re.IGNORECASE)
# "of the Palermo Convention", "of the Schedule": something named, but not a statute.
_OTHER_DOCUMENT = re.compile(r"^[\s,]*of\s+(?:the\s+)?((?:[A-Z][\w.'’-]*\s*){1,6})")  # noqa: RUF001
# "the 1973 Act", "1948 Act" and "the Act of 1961" name a statute by its year.
_LEADING_YEAR = re.compile(r"^(" + _YEAR + r")\s+(.+)$")
_ACT_OF_YEAR = re.compile(r"^(Act|Code)\s+of\s+(" + _YEAR + r")$")
_CONSTITUTION = re.compile(
    r"(?:Part\s+[IVXL]+[A-Z]?\s+of\s+(?:the\s+)?)?(?:Indian\s+)?Constitution(?:\s+of\s+India)?"
)
# More than one statute in one name: "Commission of Inquiry Act, The Gujarat Police Act and
# the Protection of Human Rights Act, 1991" is a list, not a name.
_SEVERAL = re.compile(r"\b(?:Act|Code)\b.*\b(?:Act|Code)\b")
_TAIL_WORD = re.compile(r"[A-Za-z0-9][\w.&/’'()-]*")  # noqa: RUF001
_TAIL_YEAR = re.compile(r"^\s*,?\s*(" + _YEAR + r")\b")
MAX_TAIL_WORDS = 16
TAIL_CHARS = 200

_SCC_SERIES = r"(?P<series>Cri|Crl|Civ|L\s?&\s?S|Tax)"
_CITATIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "SCC OnLine",
        re.compile(
            r"\b(?P<year>(?:19|20)\d\d)\s+SCC\s*On\s?[Ll]ine\s+(?P<court>[A-Z][A-Za-z&]*)"
            r"\s+(?P<page>\d{1,6})\b"
        ),
    ),
    (
        "SCC",
        re.compile(
            r"[(\[](?P<year>(?:18|19|20)\d\d)[)\]]\s*(?:(?P<vol>\d{1,2})\s+)?SCC"
            r"(?:\s*\(" + _SCC_SERIES + r"\))?\s+(?P<page>\d{1,4})\b"
        ),
    ),
    (
        "SCC",
        re.compile(
            r"(?<![(\[\d])\b(?P<year>(?:19|20)\d\d)\s+SCC\s*\(" + _SCC_SERIES + r"\)"
            r"\s+(?P<page>\d{1,4})\b"
        ),
    ),
    (
        "SCR",
        re.compile(
            r"[(\[]?(?P<year>(?:18|19|20)\d\d)[)\]]?\s+(?:(?P<vol>\d{1,2})\s+)?"
            r"S\.?\s?C\.?\s?R\.?\s+(?P<page>\d{1,4})\b"
        ),
    ),
    (
        "AIR",
        re.compile(
            r"\bAIR\s+(?P<year>(?:19|20)\d\d)\s+(?P<court>[A-Z][A-Za-z]{1,12})\s+(?P<page>\d{1,4})\b"
        ),
    ),
    ("INSC", re.compile(r"\b(?P<year>(?:19|20)\d\d)\s+INSC\s+(?P<page>\d{1,5})\b")),
    (
        "SCALE",
        re.compile(
            r"[(\[]?(?P<year>(?:19|20)\d\d)[)\]]?\s+(?P<vol>\d{1,2})\s+SCALE\s+(?P<page>\d{1,4})\b"
        ),
    ),
    (
        "CriLJ",
        re.compile(r"\b(?P<year>(?:19|20)\d\d)\s+Cri\.?\s?L\.?\s?J\.?\s+(?P<page>\d{1,5})\b"),
    ),
)
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


@dataclass(frozen=True, slots=True)
class StatuteRef:
    """A statute as resolved for one mention: a registry id or a slug, or nothing."""

    id: str | None
    name: str  # canonical name when known, otherwise as written ("the Act"), or ""
    resolution: Resolution


UNRESOLVED = StatuteRef(None, "", "unresolved")


@dataclass(frozen=True, slots=True)
class ProvisionRef:
    kind: ProvisionKind
    provision: str  # normalised: "302", "13(1)(d)", "498A", "Order 7 Rule 11"
    base: str  # what a filter matches: "302", "13", "498A", "Order 7 Rule 11"
    statute: StatuteRef
    char_start: int
    char_end: int
    surface: str


@dataclass(frozen=True, slots=True)
class CitationRef:
    reporter: str  # "SCC", "SCC (Cri)", "SCR", "AIR", "INSC", ...
    citation: str  # normalised: "(2014) 3 SCC 273", "[2022] 11 SCR 273", "AIR 1978 SC 597"
    char_start: int
    char_end: int
    surface: str


@dataclass(slots=True)
class ParagraphRefs:
    provisions: list[ProvisionRef] = field(default_factory=list)
    citations: list[CitationRef] = field(default_factory=list)


# ---------- step 1: what this judgment calls its statutes ----------


@dataclass(slots=True)
class JudgmentContext:
    aliases: dict[str, StatuteRef] = field(default_factory=dict)
    ambiguous: set[str] = field(default_factory=set)

    @classmethod
    def build(cls, texts: Sequence[str]) -> JudgmentContext:
        context = cls()
        # A full name with a year settles what the yearless name means later on
        # ("Companies Act" after "Companies Act, 2013"), and what "the 2013 Act" means.
        for text in texts:
            for match in _FULL_NAME.finditer(text):
                name, year = split_year(match.group(1))
                if year is None:
                    continue
                resolved = resolve_full_name(name, year)
                if resolved.id:
                    context._infer(name_key(name), resolved)
                    context._infer(
                        f"{year}act" if name.endswith("Act") else f"{year}code", resolved
                    )
        for text in texts:
            for match in _DEFINITION.finditer(text):
                name, year = split_year(match.group(1))
                resolved = resolve_full_name(name, year)
                short = (match.group(2) or match.group(3) or "").strip()
                if resolved.id and short:
                    # An explicit definition wins over anything inferred.
                    key = name_key(short)
                    context.aliases[key] = StatuteRef(resolved.id, resolved.name, "defined")
                    context.ambiguous.discard(key)
        return context

    def _infer(self, key: str, ref: StatuteRef) -> None:
        if not key or key in self.ambiguous:
            return
        known = self.aliases.get(key)
        if known is None:
            self.aliases[key] = StatuteRef(ref.id, ref.name, "defined")
        elif known.id != ref.id:
            del self.aliases[key]
            self.ambiguous.add(key)


def _registry_suffix(name: str, year: int | None) -> list[Statute]:
    """Registry statutes matching the last words of ``name``.

    Extraction sometimes takes words before a name ("Statement of Objects and Reasons of
    the Motor Vehicles Act"). An amendment act's sections are cited as the parent's
    ("Section 166 of the M.V. Amendment Act"), so it resolves to the parent, ignoring
    the amendment's year. Otherwise the year must agree, so "Bombay Stamp Act, 1958" is
    not the Indian Stamp Act, 1899.
    """
    amendment = re.search(r"\(?\bAmendment\)?", name)
    if amendment:
        name, year = (name[: amendment.start()] + name[amendment.end() :]).strip(), None
    words = name.split()
    for first in range(len(words) - 1):
        candidates = lookup(" ".join(words[first:]), year)
        exact = [s for s in candidates if year is None or s.year == year]
        if len(exact) == 1 and (amendment or year is not None or first == 0):
            return exact
    return []


def resolve_full_name(name: str, year: int | None) -> StatuteRef:
    """A statute named in full: its registry entry, or a slug when the year is given."""
    candidates = lookup(name, year)
    if len(candidates) != 1:
        candidates = _registry_suffix(name, year) or candidates
    if len(candidates) == 1:
        return StatuteRef(candidates[0].id, candidates[0].name, "named")
    key = name_key(name)
    if (
        not candidates
        and year is not None
        and key
        and key not in _GENERIC_ACT | _GENERIC_CODE
        and not _SEVERAL.search(name)
    ):
        return StatuteRef(slug(name, year), f"{name}, {year}", "named")
    return StatuteRef(None, name, "unresolved")


# ---------- step 2: provisions in a paragraph ----------


def _resolve_tail(tail: str, context: JudgmentContext) -> tuple[StatuteRef | None, int]:
    """The statute named at the start of ``tail``, and the characters it took.

    Tries the longest run of words first, so "Code of Criminal Procedure" wins over
    "Code". (None, 0) when the tail doesn't start with a statute.
    """
    start = _TAIL_START.match(tail)
    offset = start.end() if start else 0
    words = list(_TAIL_WORD.finditer(tail, offset))[:MAX_TAIL_WORDS]
    if not words or words[0].start() != offset:
        return None, 0
    for count in range(len(words), 0, -1):
        end = words[count - 1].end()
        phrase = tail[offset:end].rstrip(".,;:)")
        if not phrase:
            continue
        end = offset + len(phrase)
        name, year = split_year(phrase)
        if year is not None and name.endswith(" of"):
            name = name[:-3]
        leading = _LEADING_YEAR.match(name) or _ACT_OF_YEAR.match(name)
        if leading and year is None:
            first, second = leading.groups()
            name, year = (second, int(first)) if first.isdigit() else (first, int(second))
        after = _TAIL_YEAR.match(tail[end:]) if year is None else None
        if after:
            year, end = int(after.group(1)), end + after.end()
        key = name_key(name)
        if not key or not name[:1].isalnum():
            continue
        if year is not None and key in _GENERIC_ACT | _GENERIC_CODE:
            alias = context.aliases.get(f"{year}{'code' if key in _GENERIC_CODE else 'act'}")
            return alias or StatuteRef(None, phrase, "unresolved"), end
        if year is None and key in context.aliases:
            return context.aliases[key], end
        candidates = lookup(name, year)
        if len(candidates) != 1 and name[:1].isupper() and "Amendment" in name:
            candidates = _registry_suffix(name, year) or candidates
        if len(candidates) == 1:
            return StatuteRef(candidates[0].id, candidates[0].name, "named"), end
        if key in context.aliases:
            return context.aliases[key], end
        if candidates:
            return StatuteRef(None, phrase, "unresolved"), end
        if key in _GENERIC_ACT | _GENERIC_CODE:
            return StatuteRef(None, name, "unresolved"), end
        if _CONSTITUTION.fullmatch(name):
            return StatuteRef("constitution", BY_ID["constitution"].name, "named"), end
        if name[:1].isupper() and _STATUTE_NAME_RE.fullmatch(name):
            if year is not None and not _SEVERAL.search(name):
                return StatuteRef(slug(name, year), f"{name}, {year}", "named"), end
            return StatuteRef(None, name, "unresolved"), end
    other = _OTHER_DOCUMENT.match(tail)
    if other:
        return StatuteRef(None, other.group(1).strip(), "unresolved"), other.end()
    return None, 0


def _items(listing: str) -> list[str]:
    """ "302, 307 and 34" -> ["302", "307", "34"]; "120-B" -> "120B"."""
    parts = (re.sub(r"\s+", "", part).replace("-", "") for part in _SPLIT_ITEMS.split(listing))
    return [part for part in parts if part]


def _roman(value: str) -> int:
    if value.isdigit():
        return int(value)
    values = [_ROMAN[c] for c in value]
    return sum(-v if i + 1 < len(values) and values[i + 1] > v else v for i, v in enumerate(values))


@dataclass(slots=True)
class _Mention:
    kind: ProvisionKind
    items: list[str]
    start: int
    end: int  # end of the provision list
    statute: StatuteRef | None
    statute_end: int  # end including the statute name, if one follows


def _mentions(text: str, context: JudgmentContext) -> list[_Mention]:
    found: list[_Mention] = []
    patterns: tuple[tuple[ProvisionKind, re.Pattern[str]], ...] = (
        ("section", _SECTION_LIST),
        ("article", _ARTICLE_LIST),
    )
    for kind, pattern in patterns:
        for match in pattern.finditer(text):
            statute, used = _resolve_tail(text[match.end() : match.end() + TAIL_CHARS], context)
            found.append(
                _Mention(
                    kind,
                    _items(match.group(1)),
                    match.start(),
                    match.end(),
                    statute,
                    match.end() + used,
                )
            )
    for match in _ORDER_RULE.finditer(text):
        label = f"Order {_roman(match.group(1))} Rule {re.sub(r'\s+', '', match.group(2))}"
        statute, used = _resolve_tail(text[match.end() : match.end() + TAIL_CHARS], context)
        found.append(
            _Mention("order_rule", [label], match.start(), match.end(), statute, match.end() + used)
        )
    return sorted(found, key=lambda m: m.start)


def _known(statute: StatuteRef | None) -> bool:
    return statute is not None and statute.id is not None


def _settle(mentions: list[_Mention], text: str, other_articles: set[str]) -> None:
    """Chains share one statute; articles default to the Constitution, Order/Rule to CPC.

    ``other_articles`` holds article numbers the judgment cites from something else
    ("Article 54 of the Schedule"); a bare "Article 54" there is left unresolved.
    """
    i = 0
    while i < len(mentions):
        j = i
        while j + 1 < len(mentions) and _CHAIN_GAP.match(
            text[mentions[j].statute_end : mentions[j + 1].start]
        ):
            j += 1
        chain = mentions[i : j + 1]
        named = {m.statute.id: m.statute for m in chain if m.statute and m.statute.id}
        if len(named) == 1:
            (statute,) = named.values()
            for m in chain:
                if m.statute is None:
                    m.statute = StatuteRef(statute.id, statute.name, "inherited")
        i = j + 1
    for m in mentions:
        if m.statute is None and m.kind == "article" and not other_articles & set(m.items):
            m.statute = StatuteRef("constitution", BY_ID["constitution"].name, "default")
        elif m.kind == "order_rule" and (
            m.statute is None
            or (m.statute.id is None and name_key(m.statute.name) in _GENERIC_CODE)
        ):
            m.statute = StatuteRef("cpc", BY_ID["cpc"].name, "default")


# ---------- step 3: what the judgment is about ----------


def _dominant(paragraphs: list[list[_Mention]]) -> StatuteRef | None:
    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    for mentions in paragraphs:
        for m in mentions:
            if m.kind == "section" and m.statute and m.statute.id and m.statute.resolution in (
                "named", "defined", "inherited"
            ):  # fmt: skip
                counts[m.statute.id] += len(m.items)
                names[m.statute.id] = m.statute.name
    if not counts:
        return None
    top, n = counts.most_common(1)[0]
    if n >= DOMINANT_MIN and n / sum(counts.values()) >= DOMINANT_SHARE:
        return StatuteRef(top, names[top], "inferred")
    return None


def _infer(mentions: list[_Mention], dominant: StatuteRef | None) -> None:
    last: _Mention | None = None
    for m in mentions:
        if m.kind == "section" and not _known(m.statute):
            key = name_key(m.statute.name) if m.statute else ""
            if (
                m.statute is None
                and last
                and last.statute is not None
                and last.statute.id is not None
                and m.start - last.statute_end <= NEARBY_CHARS
            ):
                m.statute = StatuteRef(last.statute.id, last.statute.name, "inferred")
            elif dominant and (
                m.statute is None
                or (key in _GENERIC_ACT and not dominant.name.endswith("Code"))
                or (key in _GENERIC_CODE and dominant.id in _INFERABLE_CODES)
            ):
                m.statute = dominant
        if m.kind == "section" and _known(m.statute):
            last = m


# ---------- citations ----------


def normalise_citation(reporter: str, groups: dict[str, str | None]) -> tuple[str, str]:
    """(reporter, canonical citation) from a citation match's named groups."""
    year, vol, page = groups.get("year"), groups.get("vol"), groups.get("page")
    volume = f" {vol}" if vol else ""
    if reporter == "SCC":
        series = groups.get("series")
        if series:
            series = "Cri" if series == "Crl" else re.sub(r"\s", "", series).replace("&", " & ")
            reporter = f"SCC ({series})"
        return reporter, (
            f"({year}){volume} {reporter} {page}" if vol else f"{year} {reporter} {page}"
        )
    if reporter == "SCR":
        return reporter, f"[{year}]{volume} SCR {page}"
    if reporter == "AIR":
        return reporter, f"AIR {year} {groups.get('court')} {page}"
    if reporter == "SCC OnLine":
        return reporter, f"{year} SCC OnLine {groups.get('court')} {page}"
    if reporter == "SCALE":
        return reporter, f"({year}){volume} SCALE {page}"
    if reporter == "CriLJ":
        return reporter, f"{year} Cri LJ {page}"
    return reporter, f"{year} {reporter} {page}"


def extract_citations(text: str) -> list[CitationRef]:
    found: list[CitationRef] = []
    for reporter, pattern in _CITATIONS:
        for match in pattern.finditer(text):
            if any(c.char_start < match.end() and match.start() < c.char_end for c in found):
                continue  # already taken by an earlier pattern ("SCC OnLine" before "SCC")
            name, citation = normalise_citation(reporter, match.groupdict())
            found.append(CitationRef(name, citation, match.start(), match.end(), match.group(0)))
    return sorted(found, key=lambda c: c.char_start)


def citation_key(citation: str) -> str | None:
    """A judgment's own SCR or neutral citation, normalised like ``extract_citations``."""
    refs = [c for c in extract_citations(citation) if c.reporter in ("SCR", "INSC")]
    return refs[0].citation if refs else None


# ---------- the whole judgment ----------


def extract_judgment(texts: Sequence[str]) -> list[ParagraphRefs]:
    """References in each paragraph of one judgment, in paragraph order."""
    context = JudgmentContext.build(texts)
    paragraphs = [_mentions(text, context) for text in texts]
    other_articles = {
        item
        for mentions in paragraphs
        for m in mentions
        if m.kind == "article" and m.statute is not None and m.statute.id != "constitution"
        for item in m.items
    }
    for text, mentions in zip(texts, paragraphs, strict=True):
        _settle(mentions, text, other_articles)
    dominant = _dominant(paragraphs)
    results = []
    for text, mentions in zip(texts, paragraphs, strict=True):
        _infer(mentions, dominant)
        refs = ParagraphRefs(citations=extract_citations(text))
        for m in mentions:
            statute = m.statute or UNRESOLVED
            surface = text[m.start : m.statute_end]
            for item in m.items:
                base = item if m.kind == "order_rule" else item.split("(", 1)[0]
                refs.provisions.append(
                    ProvisionRef(m.kind, item, base, statute, m.start, m.statute_end, surface)
                )
        results.append(refs)
    return results
