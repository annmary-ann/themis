"""The citation verifier (#19, ADR-0004): no unsupported citation reaches the user.

For every sentence of a draft and every source it cites:

1. **Existence.** The cited label must be one of the sources the draft was given.
   Anything else is a fabricated citation and is removed.
2. **Support.** A local NLI model scores whether the cited paragraph entails the
   sentence. At or above ``pass_at`` it is supported; below ``fail_below`` it isn't;
   only the uncertain band in between goes to the LLM judge.
3. **Pruning.** Unsupported citations are removed from their sentence. A sentence left
   with no supporting citation is removed whole, never rewritten, so verification
   can't add unchecked words.

A sentence with no citation at all is a claim nobody can check, and is removed too,
unless it only says what the sources don't settle (the draft prompt asks for that).
Every check is returned as a ``Check`` so evals can measure the verifier itself.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from themis.agent.state import Passage
from themis.llm.base import LLMProvider, Message, structured
from themis.verify.nli import NLIModel, best_entailment

CITE = re.compile(r"\[S(\d+)\]")
# Abbreviations common in Indian legal writing that end in a full stop mid-sentence.
_ABBREVIATIONS = (
    "v", "vs", "no", "nos", "s", "ss", "sec", "art", "arts", "j", "jj", "cj", "cji", "dr",
    "mr", "mrs", "ms", "ltd", "co", "pvt", "ors", "anr", "viz", "i.e", "e.g", "etc", "cl",
    "para", "paras", "sub", "r", "o", "ibid", "supra",
)  # fmt: skip
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_LIMITS = re.compile(
    r"\b(sources?|judgments?|paragraphs?)\b.*\b(do not|don't|does not|doesn't|not|no)\b"
    r".*\b(settle|address|answer|say|discuss|cover|decide)",
    re.IGNORECASE,
)

Method = Literal["existence", "uncited", "nli", "judge"]


@dataclass(frozen=True, slots=True)
class Check:
    sentence: str
    label: str | None  # "S3", or None for an uncited sentence
    paragraph_id: int | None
    method: Method
    supported: bool
    entailment: float | None = None
    reason: str = ""


@dataclass(slots=True)
class Verified:
    text: str  # the pruned answer, citation markers kept for supported sources only
    kept: int
    removed: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.kept == 0


class Judgement(BaseModel):
    supported: bool = Field(description="The paragraph states or clearly implies the sentence")
    reason: str = Field(description="One sentence")


def split_sentences(text: str) -> list[str]:
    """Sentences, not split after legal abbreviations ("v.", "s.", "Art."), with a
    citation that follows a full stop ("... warrant. [S1]") kept with its sentence."""
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        for part in _SPLIT.split(paragraph.strip()):
            if pieces and _ends_with_abbreviation(pieces[-1]):
                pieces[-1] = f"{pieces[-1]} {part}"
            else:
                pieces.append(part)
    merged: list[str] = []
    for piece in pieces:
        leading = re.match(r"^((?:\[S\d+\]\s*)+)(.*)$", piece, re.DOTALL)
        if leading and merged:
            merged[-1] = f"{merged[-1]} {leading.group(1).strip()}"
            piece = leading.group(2).strip()
        if piece:
            merged.append(piece)
    return merged


def _ends_with_abbreviation(sentence: str) -> bool:
    last = sentence.rstrip().split(" ")[-1].rstrip(".").lower().lstrip("([")
    return last in _ABBREVIATIONS or bool(re.fullmatch(r"[a-z]", last))


def _claim(sentence: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"\s*\[S\d+\]", "", sentence)).strip()


class Verifier:
    def __init__(
        self,
        nli: NLIModel,
        judge: LLMProvider,
        pass_at: float = 0.7,
        fail_below: float = 0.2,
    ) -> None:
        if not 0 <= fail_below <= pass_at <= 1:
            raise ValueError("need 0 <= fail_below <= pass_at <= 1")
        self.nli = nli
        self.judge = judge
        self.pass_at = pass_at
        self.fail_below = fail_below

    def verify(self, draft: str, sources: Sequence[Passage]) -> Verified:
        result = Verified(text="", kept=0)
        kept_sentences: list[str] = []
        for sentence in split_sentences(draft):
            labels = list(dict.fromkeys(f"S{n}" for n in CITE.findall(sentence)))
            claim = _claim(sentence)
            if not labels:
                meta = bool(_LIMITS.search(claim))
                reason = "says what the sources don't settle" if meta else "no citation"
                result.checks.append(Check(claim, None, None, "uncited", meta, reason=reason))
                if meta:
                    kept_sentences.append(claim)
                else:
                    result.removed.append(claim)
                continue
            supported = {label for label in labels if self._check(claim, label, sources, result)}
            if not supported:
                result.removed.append(claim)
                continue
            pruned = CITE.sub(
                lambda m: m.group(0) if f"S{m.group(1)}" in supported else "", sentence
            )
            kept_sentences.append(
                re.sub(r"\s+([.,;:])", r"\1", re.sub(r"  +", " ", pruned)).strip()
            )
        result.text = " ".join(kept_sentences)
        result.kept = sum(1 for s in kept_sentences if CITE.search(s))
        return result

    def _check(self, claim: str, label: str, sources: Sequence[Passage], out: Verified) -> bool:
        number = int(label[1:])
        if not 1 <= number <= len(sources):
            out.checks.append(Check(claim, label, None, "existence", False,
                                    reason="cites a source the draft wasn't given"))  # fmt: skip
            return False
        passage = sources[number - 1]
        score = best_entailment(self.nli, passage.text, claim).entailment
        if score >= self.pass_at or score < self.fail_below:
            supported = score >= self.pass_at
            out.checks.append(Check(claim, label, passage.paragraph_id, "nli", supported, score))
            return supported
        judgement, _ = structured(
            self.judge,
            [
                Message(
                    "system",
                    "Decide whether the paragraph supports the sentence: it states it or "
                    "clearly implies it. A sentence that adds facts, conditions or "
                    "conclusions the paragraph doesn't contain is not supported. Reply in JSON.",
                ),
                Message("user", f"Paragraph:\n{passage.text}\n\nSentence:\n{claim}"),
            ],
            Judgement,
        )
        out.checks.append(Check(claim, label, passage.paragraph_id, "judge",
                                judgement.supported, score, judgement.reason))  # fmt: skip
        return judgement.supported
