"""Claims a source states only inside a denial, rejection or reversal (#68)."""

import json
from pathlib import Path

import pytest

from themis.verify.frames import closest_sentence, framed_problem

PROBES = {
    p["id"]: p for p in map(json.loads, Path("evals/nli/probes.jsonl").read_text().splitlines())
}

FALSE_FRAMED = ["n01a", "n01b", "n02a", "n03a", "n04a", "n05a", "n06a", "n07a", "n08a",
                "n09a", "r07", "r08"]  # fmt: skip
# n04b is left out: whole-paragraph, its best match is counsel's argument; the verifier
# gives the guard the NLI's best window, where it passes (tests/integration).
TRUE_CLAIMS = ["n01c", "n02b", "n03b", "n05b", "n06b", "n08b", "n09b", "n10b",
               "r01", "r02", "r03"]  # fmt: skip


@pytest.mark.parametrize("probe_id", FALSE_FRAMED)
def test_a_claim_of_the_framed_proposition_is_flagged(probe_id: str) -> None:
    probe = PROBES[probe_id]

    assert not probe["supported"]
    assert framed_problem(probe["claim"], probe["premise"]) is not None


@pytest.mark.parametrize("probe_id", TRUE_CLAIMS)
def test_a_claim_that_keeps_the_frame_or_matches_a_plain_sentence_is_not(probe_id: str) -> None:
    probe = PROBES[probe_id]

    assert probe["supported"]
    assert framed_problem(probe["claim"], probe["premise"]) is None


def test_the_known_cost_a_true_claim_restating_a_denied_negative() -> None:
    # "There is no rule ... that a conviction cannot rest on a hostile witness": the true
    # claim "a conviction can rest on ..." is flagged too. The guard trades this for
    # never keeping the false claim (n07a).
    probe = PROBES["n07b"]

    assert framed_problem(probe["claim"], probe["premise"]) is not None


def test_not_merely_carries_the_courts_rejection() -> None:
    premise = "We are not inclined to accept the submission that the proviso is only directory."

    assert framed_problem("The proviso is not merely directory.", premise) is None
    assert framed_problem("The proviso is only directory.", premise) is not None


def test_ties_prefer_the_sentence_that_states_the_point_plainly() -> None:
    window = "Counsel argued that the delay was explained. The delay was explained by illness."

    assert closest_sentence("The delay was explained.", window).startswith("The delay was")
