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
