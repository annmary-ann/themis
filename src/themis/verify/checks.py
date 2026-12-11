"""One verification decision, kept with the answer so evals can measure the verifier."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

# existence: cites a source the draft wasn't given; uncited: no citation at all;
# case: names a case the paragraph doesn't mention or sets aside (#67);
# quote: whole sentences of the cited paragraph, word for word (#59);
# nli: decided by the NLI score; frame: NLI passed, but the source states it only as
# denied, argued, rejected or reversed (#68); joint: supported only by its sources together;
# judge: the NLI score was uncertain and the LLM judge decided; empty: no claim to check
# (a heading or a bare label), removed without being scored (#74); contradiction: NLI
# passed, but a larger model reading the window sentence by sentence finds one that
# contradicts the claim and none that supports it (#100); fragment: supported, but another
# citation it was removed for was a word of the sentence ("The Court in [S1] and ..."), so
# the sentence is removed whole rather than left with a hole (#97).
Method = Literal[
    "existence",
    "uncited",
    "case",
    "quote",
    "nli",
    "frame",
    "contradiction",
    "fragment",
    "joint",
    "judge",
    "empty",
]


@dataclass(frozen=True, slots=True)
class Check:
    sentence: str
    label: str | None  # "S3", or None for an uncited sentence
    paragraph_id: int | None
    method: Method
    supported: bool
    entailment: float | None = None
    reason: str = ""
    # Checked against a neighbouring sentence's citation because it had none (#65)
    inherited: bool = False

    @property
    def cites(self) -> bool:
        """A citation the draft itself made (not borrowed for an uncited sentence)."""
        return self.label is not None and not self.inherited
