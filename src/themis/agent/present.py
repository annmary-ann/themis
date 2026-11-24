"""How a verified answer is laid out for each audience (ADR-0005, #37).

This runs after verification and only moves citations around: no sentence is added,
removed or reworded, so the answer the verifier checked is the answer shown.

- general: numbered markers [1], [2] in reading order, and a "Sources" list with
  each case and paragraph
- student: the same, so a student can follow each point to its paragraph
- practitioner: each marker replaced by its full pinpoint, e.g.
  "[Satender v. CBI, 2022 INSC 735, para 45]", ready to quote
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from themis.agent.state import Audience, Citation

_CITE = re.compile(r"\[S(\d+)\]")


def render(text: str, citations: Sequence[Citation], audience: Audience) -> str:
    by_label = {c.label: c for c in citations}
    if audience == "practitioner":

        def pinpoint(match: re.Match[str]) -> str:
            citation = by_label.get(f"S{match.group(1)}")
            return citation.anchor if citation else ""

        return _CITE.sub(pinpoint, text)

    numbers: dict[str, int] = {}
    for n in _CITE.findall(text):
        label = f"S{n}"
        if label in by_label and label not in numbers:
            numbers[label] = len(numbers) + 1

    def numbered(match: re.Match[str]) -> str:
        number = numbers.get(f"S{match.group(1)}")
        return f"[{number}]" if number else ""

    body = _CITE.sub(numbered, text)
    if not numbers:
        return body
    sources = [f"[{i}] {by_label[label].anchor.strip('[]')}" for label, i in numbers.items()]
    return body + "\n\nSources:\n" + "\n".join(sources)
