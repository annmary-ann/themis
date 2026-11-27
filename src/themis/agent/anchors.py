"""Turn citations written as a source's heading into its label (#72).

Sources are shown to the model as ``[S1] [A v. B, 2022 INSC 300, para 12]`` followed by
the text. Small models often cite the heading instead of the label: ``[A v. B, 2022 INSC
300, para 12]`` or "as held in A v. B, 2022 INSC 300, para 12". The verifier only reads
``[Sn]`` labels, so such a draft looked uncited and was declined whole.

Only citations that name a source the draft was given are rewritten, and only to that
source's label; the verifier then checks them like any other citation, so this can't let
an unsupported sentence through. A neutral citation without a paragraph ("2022 INSC 300")
becomes the labels of every given paragraph of that judgment, and the verifier keeps
whichever support the sentence. A paragraph that wasn't given gets no label.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from themis.agent.state import Passage

_NEUTRAL = re.compile(
    r"(?P<year>\d{4})\s+INSC\s+(?P<number>\d+)"
    r"(?:\s*,?\s*(?:para(?:graph)?s?\.?|¶)\s*(?P<para>\d+))?",
    re.IGNORECASE,
)
_BRACKET = re.compile(r"\[([^\[\]]*)\]")


def _key(match: re.Match[str]) -> tuple[str, str, str | None]:
    return match["year"], match["number"], match["para"]


def _index(sources: Sequence[Passage]) -> dict[tuple[str, str], dict[str | None, list[int]]]:
    """(year, number) -> {paragraph number: [labels]}, with None for "any paragraph"."""
    index: dict[tuple[str, str], dict[str | None, list[int]]] = {}
    for label, source in enumerate(sources, start=1):
        found = _NEUTRAL.search(source.anchor)
        if not found:
            continue
        year, number, para = _key(found)
        judgment = index.setdefault((year, number), {})
        judgment.setdefault(None, []).append(label)
        if para is not None:
            judgment.setdefault(para, []).append(label)
    return index


def _labels_for(
    match: re.Match[str], index: dict[tuple[str, str], dict[str | None, list[int]]]
) -> list[int]:
    year, number, para = _key(match)
    return index.get((year, number), {}).get(para, [])


def _markers(labels: Sequence[int]) -> str:
    return " ".join(f"[S{n}]" for n in dict.fromkeys(labels))


def label_by_anchor(text: str, sources: Sequence[Passage]) -> str:
    index = _index(sources)
    if not index:
        return text

    def bracket(match: re.Match[str]) -> str:
        inside = match.group(1)
        labels = [n for found in _NEUTRAL.finditer(inside) for n in _labels_for(found, index)]
        return _markers(labels) if labels else match.group(0)

    text = _BRACKET.sub(bracket, text)

    def inline(match: re.Match[str]) -> str:
        labels = _labels_for(match, index)
        return f"{match.group(0)} {_markers(labels)}" if labels else match.group(0)

    # What's left is outside brackets: keep the words (they're part of the sentence) and
    # add the label after them.
    parts = re.split(r"(\[[^\[\]]*\])", text)
    return "".join(p if p.startswith("[") else _NEUTRAL.sub(inline, p) for p in parts)
