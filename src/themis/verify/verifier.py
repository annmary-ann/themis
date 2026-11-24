"""The citation verifier (#19, ADR-0004): no unsupported citation reaches the user.

For every sentence of a draft and every source it cites:

1. **Existence.** The cited label must be one of the sources the draft was given.
   Anything else is a fabricated citation and is removed.
2. **Support.** A local NLI model scores whether the cited paragraph entails the
   sentence. At or above ``pass_at`` it is supported; below ``fail_below`` it isn't;
   only the uncertain band in between goes to the LLM judge.
3. **Joint support.** A sentence citing several sources for different parts of it
   ("arrest needs no warrant [S1] but reasons must be recorded [S2]") may be
   entailed by no single source. If none supports it alone, the cited paragraphs are
   checked together, with the same thresholds and judge.
4. **Pruning.** Unsupported citations are removed from their sentence. A sentence left
   with no supporting citation is removed whole, never rewritten, so verification
   can't add unchecked words.

A sentence with no citation at all is a claim nobody can check, and is removed too,
unless it only says what the sources don't settle (the draft prompt asks for that).
Every decision is returned as a ``Check`` so evals can measure the verifier itself.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from themis.agent.state import Passage
from themis.config import Settings
from themis.llm.base import LLMProvider, Message, structured
from themis.verify.checks import Check
from themis.verify.nli import NLIModel, best_entailment

CITE = re.compile(r"\[S(\d+)\]")
# Abbreviations common in Indian legal writing that end in a full stop mid-sentence.
_ABBREVIATIONS = (
    "v", "vs", "no", "nos", "s", "ss", "sec", "art", "arts", "j", "jj", "cj", "cji", "dr",
    "mr", "mrs", "ms", "ltd", "co", "pvt", "ors", "anr", "viz", "i.e", "e.g", "etc", "cl",
    "para", "paras", "sub", "r", "o", "ibid", "supra",
)  # fmt: skip
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_BULLET = re.compile(r"^(\s*(?:[-*•]|\d{1,2}[.)])\s+)")
_LIMITS = re.compile(
    r"\b(sources?|judgments?|paragraphs?)\b.*\b(do not|don't|does not|doesn't|not|no)\b"
    r".*\b(settle|address|answer|say|discuss|cover|decide)",
    re.IGNORECASE,
)
JUDGE_SYSTEM = (
    "Decide whether the paragraphs support the sentence: they state it or clearly imply "
    "it. A sentence that adds facts, conditions or conclusions the paragraphs don't "
    "contain is not supported. Reply in JSON."
)


@dataclass(slots=True)
class Verified:
    text: str  # the pruned answer, citation markers kept for supported sources only
    kept: int  # cited sentences that survived
    removed: list[str] = field(default_factory=list)  # sentences removed whole
    checks: list[Check] = field(default_factory=list)

    @property
    def empty(self) -> bool:
        return self.kept == 0

    @property
    def citations_removed(self) -> int:
        return sum(1 for c in self.checks if c.label is not None and not c.supported)


class Judgement(BaseModel):
    supported: bool = Field(description="The paragraphs state or clearly imply the sentence")
    reason: str = Field(description="One sentence")


def split_sentences(text: str) -> list[str]:
    """Sentences of one line or paragraph, not split after legal abbreviations ("v.",
    "s.", "Art."), with a citation that follows a full stop ("... warrant. [S1]") kept
    with its sentence."""
    pieces: list[str] = []
    for part in _SPLIT.split(text.strip()):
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


def _tidy(text: str) -> str:
    return re.sub(r"\s+([.,;:])", r"\1", re.sub(r"  +", " ", text)).strip()


def _claim(sentence: str) -> str:
    """The sentence as the NLI model and judge read it: without citation markers."""
    return _tidy(CITE.sub("", sentence))


def _keep_only(sentence: str, supported: set[str]) -> str:
    def marker(match: re.Match[str]) -> str:
        return match.group(0) if f"S{match.group(1)}" in supported else ""

    return _tidy(CITE.sub(marker, sentence))


def build_verifier(settings: Settings) -> Verifier:
    """The verifier with the local NLI model (downloaded on first use, ~90 MB)."""
    from themis.verify.nli import OnnxNLI

    return Verifier(
        OnnxNLI(settings.verify_model, settings.data_dir / "models"),
        pass_at=settings.verify_pass_at,
        fail_below=settings.verify_fail_below,
    )


class Verifier:
    def __init__(self, nli: NLIModel, pass_at: float = 0.7, fail_below: float = 0.2) -> None:
        if not 0 <= fail_below <= pass_at <= 1:
            raise ValueError("need 0 <= fail_below <= pass_at <= 1")
        self.nli = nli
        self.pass_at = pass_at
        self.fail_below = fail_below

    def verify(self, draft: str, sources: Sequence[Passage], judge: LLMProvider) -> Verified:
        """Check every sentence of ``draft`` against the ``sources`` it was written from.
        ``judge`` decides only the sentences whose NLI score is uncertain."""
        result = Verified(text="", kept=0)
        blocks: list[str] = []
        for block in re.split(r"\n\s*\n", draft.strip()):
            lines: list[str] = []
            for line in block.splitlines():
                bullet = _BULLET.match(line)
                prefix = bullet.group(1) if bullet else ""
                kept = [
                    checked
                    for sentence in split_sentences(line[len(prefix) :])
                    if (checked := self._sentence(sentence, sources, judge, result))
                ]
                if kept:
                    lines.append(prefix + " ".join(kept))
            if lines:
                blocks.append("\n".join(lines))
        result.text = "\n\n".join(blocks)
        return result

    def _sentence(
        self, sentence: str, sources: Sequence[Passage], judge: LLMProvider, out: Verified
    ) -> str:
        """The sentence with only its supported citations, or "" if it's removed."""
        claim = _claim(sentence)
        labels = list(dict.fromkeys(f"S{n}" for n in CITE.findall(sentence)))
        if not labels:
            meta = bool(_LIMITS.search(claim))
            reason = "says what the sources don't settle" if meta else "no citation"
            out.checks.append(Check(claim, None, None, "uncited", meta, reason=reason))
            if not meta:
                out.removed.append(claim)
            return claim if meta else ""

        given: dict[str, Passage] = {}
        for label in labels:
            number = int(label[1:])
            if 1 <= number <= len(sources):
                given[label] = sources[number - 1]
            else:
                reason = "cites a source the draft wasn't given"
                out.checks.append(Check(claim, label, None, "existence", False, reason=reason))

        decided = [self._support(claim, label, [p], judge) for label, p in given.items()]
        supported = {c.label for c in decided if c.supported and c.label}
        if not supported and len(given) > 1:
            joint = self._support(claim, None, list(given.values()), judge)
            if joint.supported:
                reason = joint.reason or "supported by its cited sources together"
                decided = [
                    Check(claim, label, p.paragraph_id, "joint", True, joint.entailment, reason)
                    for label, p in given.items()
                ]
                supported = set(given)
        out.checks.extend(decided)

        if not supported:
            out.removed.append(claim)
            return ""
        out.kept += 1
        return _keep_only(sentence, supported)

    def _support(
        self, claim: str, label: str | None, passages: list[Passage], judge: LLMProvider
    ) -> Check:
        premise = "\n\n".join(p.text for p in passages)
        paragraph_id = passages[0].paragraph_id if len(passages) == 1 else None
        score = best_entailment(self.nli, premise, claim).entailment
        if score >= self.pass_at or score < self.fail_below:
            return Check(claim, label, paragraph_id, "nli", score >= self.pass_at, score)
        judgement, _ = structured(
            judge,
            [Message("system", JUDGE_SYSTEM),
             Message("user", f"Paragraphs:\n{premise}\n\nSentence:\n{claim}")],
            Judgement,
        )  # fmt: skip
        return Check(claim, label, paragraph_id, "judge", judgement.supported, score,
                     judgement.reason)  # fmt: skip
