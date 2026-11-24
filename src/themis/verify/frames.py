"""Claims the source states only inside a denial, a rejected submission or a reversed
decision (#68).

Judgments constantly state propositions they don't hold: "it cannot be laid down as a
rule of law that X", "the contention that X is misconceived", "counsel argued that X; we
are unable to agree", "although the trial court held X, the High Court ...". The text of
X is right there, so an NLI model scores a claim of X as entailed: on the #68 probe set
every model tried, from 87 MB to 244 MB, passed "a dying declaration cannot form the sole
basis of conviction unless corroborated" at 0.99 or more against Kushal Rao's statement
that this is *not* the law. Larger models passed more such claims, not fewer.

So after NLI passes a claim, this check reads the sentence of the best window that
matches the claim most closely. If that sentence frames its content as denied, argued,
rejected or reversed, and the claim doesn't carry the frame itself ("there is no
absolute rule that ...", "counsel argued that ...", "the High Court held ..."), the
claim fails. It only ever removes a sentence: a true claim restating the framed text
without the frame (rare) is lost, never a false one kept.
"""

from __future__ import annotations

import re

from themis.verify.sentences import split_sentences

# The premise sentence presents something it doesn't assert.
_FRAME = re.compile(
    r"cannot be (?:said|laid down|held|accepted|countenanced)|"
    r"(?:it|this) is not (?:the law|correct|possible to hold|the case)|"
    r"(?:there is )?no (?:absolute )?(?:rule|principle|proposition)(?: of law| of prudence)?|"
    r"\b(?:contention|submission|argument|plea|stand)\b[^.]{0,120}?\bthat\b|"
    r"\b(?:argued|submitted|contended|urged|pleaded|canvassed)\b[^.]{0,40}?\bthat\b|"
    r"\bis (?:misconceived|untenable|without (?:any )?merit|not sustainable|rejected|"
    r"not (?:correct|acceptable|well[- ]founded))|"
    r"\b(?:although|though|while)\s+the\s+(?:trial court|high court|tribunal|"
    r"learned single judge|appellate court|commission)\b|"
    r"\b(?:erred|set aside|reversed|altered|overruled)\b|"
    r"\bthe\s+(?:trial court|high court|tribunal|learned single judge|appellate court|"
    r"commission|division bench)\s+(?:had\s+)?(?:held|found|observed|concluded|opined)\b",
    re.IGNORECASE,
)
# The claim keeps the frame, so it reports the denial or the argument correctly.
_MIRROR = re.compile(
    r"\bno (?:absolute |hard and fast )?(?:rule|principle|proposition)\b|"
    r"\bnot (?:the law|necessarily|always|every|in every|by itself|an absolute|merely|only)\b|"
    r"\bdoes not by itself\b|\bcannot be (?:said|laid down)\b|"
    r"\b(?:argued|submitted|contended|urged|pleaded|contention|submission|argument)\b|"
    r"\b(?:rejected|not accepted|misconceived|untenable|erred|set aside|reversed|"
    r"altered|overruled)\b|"
    r"\b(?:trial court|high court|tribunal|single judge|appellate court|commission)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-z0-9]+")
_STOP_WORDS = (
    "a", "an", "the", "of", "to", "in", "on", "by", "for", "and", "or", "is", "are", "was",
    "be", "that", "it", "this", "as",
)  # fmt: skip
_STOP = frozenset(_STOP_WORDS)


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


def closest_sentence(claim: str, window: str) -> str:
    """The window's sentence sharing the most words with the claim; on a tie, one that
    doesn't frame its content, so a plain statement of the point wins."""
    wanted = _words(claim)
    sentences = split_sentences(" ".join(window.split())) or [window]
    return max(sentences, key=lambda s: (len(wanted & _words(s)), _FRAME.search(s) is None))


def framed_problem(claim: str, window: str) -> str | None:
    """Why ``claim`` isn't supported by ``window`` despite a high NLI score, or None."""
    sentence = closest_sentence(claim, window)
    frame = _FRAME.search(sentence)
    if frame is None or _MIRROR.search(claim):
        return None
    return f"the paragraph states this only inside '{frame.group(0).strip()}'"
