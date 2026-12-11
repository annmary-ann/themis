"""Case-name attribution (#67): is a claim credited to a case its source actually relies on?

The NLI model checks a proposition, not who it is credited to. "In Palvinder Kaur, the
court held that hostile witnesses can be believed" passes NLI against a paragraph that
states that rule, even though the paragraph calls Palvinder Kaur distinguishable and
takes the rule from another case. A claim credited to the wrong case, or to a case the
source never mentions, is a fabricated citation in substance.

So, before NLI, every case the claim names must:

1. **appear** in the cited paragraph or in the cited judgment's own title, matched on
   the party names that identify it (fuzzily, because reports misspell names: the
   judgment that prompted this spells Hanumant "Hamunant"), and
2. **not be one the paragraph sets aside**: if the paragraph says, in the sentence that
   names the case, that it is distinguishable, not applicable, overruled, per incuriam
   or not good law, the claim must say so too.

The check only ever removes a citation, never adds one. It matches names it can parse:
"A v. B", "A (supra)" and "the A case". Others go to NLI as before.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from difflib import SequenceMatcher

from themis.agent.state import Passage
from themis.references.extract import extract_citations
from themis.verify.sentences import split_sentences

_NAME = r"[A-Z][\w.'&-]*"
_PARTY = rf"{_NAME}(?:\s+(?:{_NAME}|of|and|&))*"
_VERSUS = re.compile(rf"({_PARTY})\s+(?:v\.|vs\.?|versus)\s+({_PARTY})")
_SUPRA = re.compile(rf"((?:{_NAME}\s+){{0,3}}{_NAME})\s*\(supra\)")
_CASE = re.compile(rf"\bthe\s+((?:{_NAME}\s+){{0,3}}{_NAME})\s+case\b")
# Names after "in", only where the sentence credits them with something, so places
# ("in Delhi") and provisions ("in Section 41") aren't read as cases:
#   "The court in Palvinder Kaur and Hanumant held ..."
#   "In Mrinal Das, the court observed ..."
_NAMES = rf"{_NAME}(?:\s+{_NAME})*(?:\s*(?:,|and|&)\s*{_NAME}(?:\s+{_NAME})*)*"
_VERB = (
    r"(?:held|observed|ruled|said|stated|noted|found|emphasi[sz]ed|clarified|explained|"
    r"recognised|recognized|declared|reiterated|laid\s+down)"
)
_COURT_IN = re.compile(rf"\bcourt\s+in\s+({_NAMES})\s+(?:\w+\s+)?{_VERB}")
_IN_THEN_COURT = re.compile(
    rf"\b[Ii]n\s+({_NAMES})\s*,?\s*(?:the\s+(?:\w+\s+)?court|this\s+court|it)\s+(?:\w+\s+)?{_VERB}"
)
_SET_ASIDE = re.compile(
    r"distinguishable|distinguished|not applicable|no application|inapplicable|"
    r"does not apply|do not apply|overrul|per incuriam|not (?:lay(?:ing)? down )?good law",
    re.IGNORECASE,
)
# Words that don't identify a case: parties every other case shares, and sentence words
# the name patterns can pick up ("In", "The Court").
_GENERIC_WORDS = (
    "state", "union", "india", "of", "the", "and", "ors", "anr", "others", "another",
    "shri", "smt", "sri", "m/s", "ltd", "pvt", "co", "company", "corporation",
    "commissioner", "government", "bank", "municipal", "council", "board", "authority",
    "in", "this", "that", "court", "supreme", "high", "hon'ble", "see", "also", "per",
    "judgment", "case", "cases", "decision", "appellant", "respondent", "petitioner",
    "accused", "article", "articles", "section", "sections", "act", "code", "rule",
    "rules", "order", "chapter", "schedule", "constitution", "supra",
)  # fmt: skip
_GENERIC = frozenset(_GENERIC_WORDS)


def named_cases(claim: str) -> list[set[str]]:
    """The cases a claim names, each as the set of words that identify it."""
    cases = []
    for first, second in _VERSUS.findall(claim):
        words = _distinctive(first) or _distinctive(second)
        if words:
            cases.append(words)
    names: list[str] = []
    for pattern in (_SUPRA, _CASE):
        names += pattern.findall(claim)
    for pattern in (_COURT_IN, _IN_THEN_COURT):
        for group in pattern.findall(claim):
            names += re.split(r"\s*(?:,|\band\b|&)\s*", group)
    for name in names:
        words = _distinctive(name)
        if words and words not in cases:
            cases.append(words)
    return cases


_PUBLIC_PARTY = re.compile(r"(?i)^\s*(?:in\s+)?(?:the\s+)?(?:state|union|government)\s+of\b")


def _distinctive(name: str) -> set[str]:
    if _PUBLIC_PARTY.match(name):  # "State of Bihar" is a party to countless cases
        return set()
    return {
        w for w in re.findall(r"[a-z][a-z'-]+", name.lower()) if w not in _GENERIC and len(w) > 2
    }


def _similar(word: str, other: str) -> bool:
    if word == other:
        return True
    if min(len(word), len(other)) < 5:
        return False
    return SequenceMatcher(None, word, other).ratio() >= 0.75


def _mentions(text_words: Sequence[str], case: set[str]) -> bool:
    return all(any(_similar(w, t) for t in text_words) for w in case)


# "1992 SCC 474": the year and page of an SCC report without its volume. Judgments never
# write it like this, so the reference extractor doesn't look for it, but models do (#98).
_BARE_SCC = re.compile(
    r"(?<![(\[\d])\b(?P<year>(?:19|20)\d\d)\s+SCC\s+(?P<page>\d{1,4})\b(?!\s*\()"
)


def reports(text: str) -> dict[tuple[str, str, str], str]:
    """Every reporter citation in ``text``, as written, by (report series, year, page).
    The volume and the SCC sub-series are left out: a sentence that writes
    "(1992) SCC 474" for the paragraph's "(1992) 1 SCC 474" gives the same report."""
    found = {}
    for ref in extract_citations(text):
        series = "SCC" if ref.reporter.startswith("SCC (") else ref.reporter
        numbers = re.findall(r"\d+", ref.citation)
        found[series, numbers[0], numbers[-1]] = ref.surface
    for match in _BARE_SCC.finditer(text):
        found["SCC", match["year"], match["page"]] = match[0]
    return found


def citation_problem(claim: str, passages: Sequence[Passage]) -> str | None:
    """Why a reporter citation the claim writes out isn't backed by ``passages`` (#98).

    The NLI model reads "Munnu Raja v. State of M.P., 1992 SCC 474" as a name; it never
    checks the year and page. Every citation the claim writes must appear in the cited
    paragraph or in its judgment's title, which carries the judgment's own neutral
    citation. A wrong one is a fabricated citation the reader can't tell from a real one.
    """
    written = reports(claim)
    if not written:
        return None
    known = reports("\n".join(f"{p.anchor}\n{p.text}" for p in passages))
    if missing := [surface for key, surface in written.items() if key not in known]:
        return f"writes a citation the cited paragraph doesn't give ({missing[0].strip()})"
    return None


def case_problem(claim: str, passages: Sequence[Passage]) -> str | None:
    """Why the claim's case attribution isn't supported by ``passages``, or None."""
    if problem := citation_problem(claim, passages):
        return problem
    cases = named_cases(claim)
    if not cases:
        return None
    text = "\n\n".join(p.text for p in passages)
    titles = " ".join(p.anchor for p in passages)
    known = re.findall(r"[a-z][a-z'-]+", f"{text} {titles}".lower())
    claim_sets_aside = bool(_SET_ASIDE.search(claim))
    sentences = [
        (s, re.findall(r"[a-z][a-z'-]+", s.lower()))
        for s in split_sentences(" ".join(text.split()))
    ]
    for case in cases:
        name = " ".join(sorted(case))
        if not _mentions(known, case):
            return f"names a case the cited paragraph doesn't mention ({name})"
        if claim_sets_aside:
            continue
        for sentence, words in sentences:
            if _mentions(words, case) and _SET_ASIDE.search(sentence):
                return f"the cited paragraph distinguishes or sets aside {name}"
    return None
