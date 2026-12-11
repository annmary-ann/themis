"""Sentence splitting that knows Indian legal writing (#19, #59).

Used for drafts (each sentence is a claim to check) and for cited paragraphs (the NLI
model reads them a few sentences at a time). It doesn't split after abbreviations such
as "v.", "s.", "Art." or "U.P.", and keeps a citation printed after the full stop
("... warrant. [S1]") with its sentence.
"""

from __future__ import annotations

import re

# Abbreviations common in Indian legal writing that end in a full stop mid-sentence.
_ABBREVIATIONS = (
    "v", "vs", "no", "nos", "s", "ss", "sec", "art", "arts", "j", "jj", "cj", "cji", "dr",
    "mr", "mrs", "ms", "ltd", "co", "pvt", "ors", "anr", "viz", "i.e", "e.g", "etc", "cl",
    "para", "paras", "sub", "r", "o", "ibid", "supra",
    "md", "mohd", "smt", "km", "kum", "sh", "st", "lt", "col", "capt", "prof", "hon",
)  # fmt: skip
_SPLIT = re.compile(
    r"(?<=[.!?])\s+(?=[\"'(\[\u201c\u2018]?[A-Z0-9])"
)  # \u201c \u2018: curly quotes
# Citations that open a piece belong to the sentence before ("... warrant. [S1] Bail
# ..."), but only when a space or the end follows them: in "[S1]'s conditions ..." the
# label is part of the sentence, and moving it left the fragment "'s conditions" (#81).
# Nor when a lower-case word follows: in "[S3] and [S4] further clarify ..." or "[S5]
# reiterates ..." the labels are the sentence's subject (#97).
_LEADING_CITES = re.compile(r"^((?:\[S\d+\]\s*)*\[S\d+\][.,;:]?)(?:\s+(?![a-z])(.*))?$", re.DOTALL)


def split_sentences(text: str) -> list[str]:
    pieces: list[str] = []
    for part in _SPLIT.split(text.strip()):
        if pieces and _ends_with_abbreviation(pieces[-1]):
            pieces[-1] = f"{pieces[-1]} {part}"
        else:
            pieces.append(part)
    merged: list[str] = []
    for piece in pieces:
        leading = _LEADING_CITES.match(piece)
        if leading and merged:
            merged[-1] = f"{merged[-1]} {leading.group(1).strip()}"
            piece = (leading.group(2) or "").strip()
        if piece:
            merged.append(piece)
    return merged


def _ends_with_abbreviation(sentence: str) -> bool:
    last = sentence.rstrip().split(" ")[-1].rstrip(".").lower().lstrip("([")
    return last in _ABBREVIATIONS or bool(re.fullmatch(r"[a-z]", last))


def normalise(text: str) -> str:
    """Lower case, words only: how two texts are compared for an exact quote."""
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))
