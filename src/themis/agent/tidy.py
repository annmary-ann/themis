"""Remove a small model's repetition from a draft before it is verified (#37).

Asked for a practitioner answer, qwen2.5:3b sometimes loops and writes the same paragraph
four times. Each copy is true, so the verifier keeps them all (and spends a check on
every repeated citation), and the reader gets the same sentence four times. It also
writes the same label twice in one group: "[S1] [S2] [S3] [S1]".

Both are fixed by deleting, never by rewording: a sentence whose words (citations
aside) already appeared earlier is dropped, and a label repeated within one group of
adjacent citations is dropped. Line and paragraph breaks are kept, so lists stay lists.
"""

from __future__ import annotations

import re

from themis.verify.sentences import normalise, split_sentences

_CITE = re.compile(r"\[S\d+\]")
_GROUP = re.compile(r"\[S\d+\](?:[\s,;]*\[S\d+\])+")
_BLOCKS = re.compile(r"\n\s*\n")


def _one_of_each(match: re.Match[str]) -> str:
    return " ".join(dict.fromkeys(_CITE.findall(match.group(0))))


def collapse_repeated_citations(text: str) -> str:
    """ "[S1] [S2] [S3] [S1]" -> "[S1] [S2] [S3]"."""
    return _GROUP.sub(_one_of_each, text)


def drop_repeats(text: str) -> str:
    """The draft with every sentence that repeats an earlier one removed."""
    seen: set[str] = set()
    blocks = []
    for block in _BLOCKS.split(text.strip()):
        lines = []
        for line in block.split("\n"):
            kept = []
            for sentence in split_sentences(line):
                words = normalise(_CITE.sub(" ", sentence))
                if words and words in seen:
                    continue
                seen.add(words)
                kept.append(sentence)
            if kept:
                lines.append(" ".join(kept))
        if lines:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def tidy(text: str) -> str:
    return drop_repeats(collapse_repeated_citations(text))
