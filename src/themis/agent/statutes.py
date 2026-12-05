"""Does the answer come from judgments about the statute the question names? (#79)

A question that names an Act ("How has the Supreme Court interpreted the
Telecommunications Act, 2023?") can only be answered from judgments that mention that
Act. In the #77 eval, u08 asked exactly that (no judgment in the corpus applies it); the
verifier kept two true sentences about consumer forums, and #74's topic check didn't run
because only half the draft was removed. This check runs on every answer, but only acts
when the question names a statute and none of the cited *judgments* mention it anywhere.
Whole judgments, not the cited paragraphs: deep in a judgment the statute is "the Act" or
"the 1985 Act".

Names are matched loosely, so a correct answer isn't lost to wording: the name's words in
order with up to four words between them ("Domestic Violence Act" matches "Protection of
Women from Domestic Violence Act"; "Depositors Act" matches "Depositors (in Financial
Establishments) Act"), an acronym in the question matches its expansion ("NDPS Act"
matches "Narcotic Drugs and Psychotropic Substances Act"), and a full name matches its
acronym ("Bharatiya Nyaya Sanhita" matches "BNS"). Measured in docs/results.md.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_KINDS = ("Act", "Code", "Sanhita", "Adhiniyam")
_SMALL = frozenset({"of", "and", "the", "for", "on", "from", "to", "in"})
_JOIN = r"(?:of|and|the|for|on|from|to|in)"
# A capitalised word, optionally bracketed or possessive: "Waqf", "(Amendment)", "Uttarakhand's".
_WORD = r"\(?[A-Z][\w&-]*(?:'s)?\)?"
_NAME = re.compile(
    rf"(?<![\w(])({_WORD}\s+(?:(?:{_JOIN}\s+)*{_WORD}\s+){{0,6}}(?:{'|'.join(_KINDS)}))\b"
)
GAP = 4  # words allowed between two words of a name
# Capitalised only because they open the sentence: "Is the Online Gaming ... Act".
_OPENERS = re.compile(
    r"^(?:(?:is|are|was|were|does|do|did|can|could|should|must|may|will|would|what|how|"
    r"when|which|who|why|has|have|had|under|in|a|an|the)\s+)+",
    re.IGNORECASE,
)


def named_statutes(question: str) -> list[str]:
    """The statutes a question names: "the NDPS Act" -> ["NDPS Act"]. A bare "the 2013
    Act" names nothing."""
    names = (_OPENERS.sub("", m.group(1)) for m in _NAME.finditer(question))
    return [n for n in names if n.split()[0] not in _KINDS]


def _normal(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _word(w: str) -> str:
    stem = w[:-1] if w.endswith("s") and len(w) > 3 else w
    return rf"{re.escape(stem)}s?"


def _patterns(name: str) -> list[str]:
    words = [w for w in re.findall(r"[A-Za-z]+(?:'s)?", name) if not w.endswith("'s")]
    core = [w for w in words if w.lower() not in _SMALL]
    parts = []
    for w in core:
        if w.isupper() and len(w) >= 2:  # an acronym: itself, or words with those initials
            spelled = rf"\w*\s+(?:{_JOIN}\s+)*".join(re.escape(c) for c in w.lower())
            parts.append(rf"(?:{w.lower()}|{spelled}\w*)")
        else:
            parts.append(_word(w.lower()))
    gap = rf"(?:\s+\S+){{0,{GAP}}}?\s+"
    patterns = [r"\b" + gap.join(parts) + r"\b"]
    initials = "".join(w[0] for w in core if not w.isupper()).lower()
    if len(initials) >= 3:  # "Bharatiya Nyaya Sanhita" -> "bns"
        patterns.append(rf"\b{initials}\b")
    if len(initials) >= 3 and core[-1] in _KINDS:  # "... Protection Act" -> "dpdp act"
        patterns.append(rf"\b{initials[:-1]}\s+{core[-1].lower()}\b")
    return patterns


def mentions(name: str, text: str) -> bool:
    normal = _normal(text)
    return any(re.search(p, normal) for p in _patterns(name))


def missing_statute(question: str, judgments: Iterable[str]) -> str | None:
    """The statute the question names when none of the cited judgments mention any of the
    statutes it names; None when the answer may stand (or the question names none)."""
    names = named_statutes(question)
    if not names:
        return None
    texts = list(judgments)
    if any(mentions(n, t) for n in names for t in texts):
        return None
    return names[0]


# "Section 305", "Sections 12 and 25", "S. 41A", "section 2(xvii)(a)", "u/s 37(1)", with a
# trailing "of" so "under Section 12 of the Act" reads "under the Act" once it's gone.
_NUM = r"\d+[A-Z]?(?:\([\w.]+\))*"
_SECTION = re.compile(
    rf"\b(?:u/s\.?|sections?|secs?\.?|ss?\.)\s*({_NUM}(?:\s*(?:,|and|or|&)\s*{_NUM})*)"
    r"(?:\s+of\b)?",
    re.IGNORECASE,
)


def _numbers(text: str) -> set[str]:
    return {m.lower() for m in re.findall(r"\d+[a-z]?", text, re.IGNORECASE)}


def drop_invented_sections(query: str, question: str) -> str:
    """The query without section numbers the question doesn't give (#83).

    Asked for "the statute and section involved", qwen2.5:3b writes a number from memory,
    and in every eval run it was wrong ("Section 305 IPC" for drunk driving, "Section
    220(2)" for Permanent Lok Adalats). A wrong number pulls in paragraphs about another
    offence, so it is removed and the statute's name is left to do the work.
    """
    given = _numbers(question)

    def keep_or_drop(m: re.Match[str]) -> str:
        cited = re.findall(r"\d+[A-Z]?", m.group(1), re.IGNORECASE)
        return m.group(0) if all(n.lower() in given for n in cited) else " "

    return " ".join(_SECTION.sub(keep_or_drop, query).split())
