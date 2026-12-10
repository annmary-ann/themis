"""Does what survived verification still answer the question? (#74)

The verifier removes every unsupported sentence, so what is left is true, but it can be
beside the point. In the #72 eval a question about snatching under the Bharatiya Nyaya
Sanhita (not in the corpus) kept one sentence of 33, about cheating versus criminal
breach of trust, and was shown as an answer.

The check is deliberately narrow, and needs no model call. It applies only when the
verifier removed most of the draft, the case where a stray true sentence is all that's
left, and it declines only when the kept text shares fewer than two content words with
the question. Words are compared by their first five letters, a crude stem that matches
"snatch"/"snatching" and "tariff"/"tariffs". Measured on the saved eval runs in
docs/results.md.
"""

from __future__ import annotations

import re

from themis.verify.sentences import split_sentences

# Words every legal question shares, so they say nothing about the topic.
_GENERIC = frozenset(
    re.findall(
        r"\w+",
        """
    about also been being can cannot could court courts decide decided decision does
    from have held hold holds how india indian into judgment judgments law laws legal
    made make may mean means might must order orders party parties person persons
    principle principles provision provisions right rights rule ruled rules said
    section sections shall should state such supreme that their there this under
    what when whether which will with would act acts case cases apply applied applies
    application
    """,
    )
)
_TOKEN = re.compile(r"[a-z0-9]+")
_LABEL = re.compile(r"\[S\d+\]")
STEM = 5
MOSTLY_REMOVED = 0.75  # share of drafted sentences the verifier removed
MIN_SHARED = 2


def _stems(text: str) -> set[str]:
    return {t[:STEM] for t in _TOKEN.findall(_LABEL.sub(" ", text.lower()))}


def topic_terms(question: str) -> set[str]:
    return {
        t[:STEM]
        for t in _TOKEN.findall(question.lower())
        if (len(t) >= 4 or t.isdigit()) and t not in _GENERIC
    }


def off_topic(question: str, kept_text: str, kept: int, removed: int) -> bool:
    """True when the verifier removed most of the draft and the rest isn't about the
    question: then the agent declines instead of showing it."""
    if kept + removed == 0 or removed / (kept + removed) < MOSTLY_REMOVED:
        return False
    terms = topic_terms(question)
    if not terms:
        return False
    return len(terms & _stems(kept_text)) < min(MIN_SHARED, len(terms))


# A sentence that only reports what someone other than the Supreme Court said: a lower
# court's ruling or a party's argument (#101). True, but not the law the judgment lays
# down, and the Court often reverses or rejects it in the same judgment.
_OTHER_COURT = (
    r"(?:high\s+court|trial\s+court|sessions\s+court|lower\s+court|courts?\s+below|"
    r"learned\s+single\s+judge|single\s+judge|division\s+bench|tribunal|nclat|nclt|"
    r"appellate\s+(?:court|tribunal|authority)|(?:district|state|national)\s+commission|"
    r"magistrate|first\s+appellate\s+court)"
)
_PARTY = (
    r"(?:learned\s+)?(?:senior\s+)?(?:counsel|advocate|appellants?|respondents?|"
    r"petitioners?|prosecution|defence|complainant|accused|the\s+state)"
)
_REPORTED = re.compile(
    rf"^(?:the\s+)?(?:learned\s+)?{_OTHER_COURT}\b[^.;]{{0,80}}?\b(?:held|ruled|found|"
    r"observed|concluded|decided|dismissed|allowed|rejected|opined|noted|reasoned|"
    r"took\s+the\s+view|was\s+of\s+the\s+view|had\s+held|had\s+ruled)\b|"
    rf"^(?:the\s+)?{_PARTY}\b[^.;]{{0,80}}?\b(?:argued|contended|submitted|urged|pleaded|"
    r"claimed|relied|asserted|maintained)\b",
    re.IGNORECASE,
)


def reports_another_view(sentence: str) -> bool:
    """Whether the sentence only reports a lower court's ruling or a party's argument."""
    return bool(_REPORTED.search(_LABEL.sub("", sentence).strip()))


_BULLET = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")


def only_context(kept_text: str) -> bool:
    """True when every kept sentence reports someone else's view: the answer says
    nothing about what the Supreme Court decided, so the agent declines (#101). In t03
    the one sentence left was the High Court's ruling, which the Supreme Court reversed
    in the same judgment; shown alone, it told the reader the opposite of the law."""
    sentences = [
        s
        for line in kept_text.splitlines()
        for s in split_sentences(_BULLET.sub("", line).strip())
        if s.strip()
    ]
    return bool(sentences) and all(reports_another_view(s) for s in sentences)
