"""Claims credited to the wrong case, or to a case the source never mentions (#67)."""

import pytest

from tests.fakes import OverlapNLI
from themis.agent.state import Passage
from themis.llm.fake import FakeProvider
from themis.verify.cases import case_problem, named_cases
from themis.verify.verifier import Verifier

# Karan Singh v. State of U.P., 2022 INSC 253, para 32, as printed (note "Hamunant").
KARAN_SINGH = Passage(
    32,
    "[KARAN SINGH v. THE STATE OF UTTAR PRADESH & ORS, 2022 INSC 253, para 32]",
    "32. The judgments of this Court in Palvinder Kaur (supra) and in Hamunant (supra), "
    "which pertain to confession and/or admission are distinguishable on facts. On the "
    "other hand, in Mrinal Das and Others v. State of Tripura, this Court held that it is "
    "well settled that in a criminal trial, credible evidence of even hostile witnesses can "
    "form the basis of conviction.",
)
ARNESH = Passage(
    25,
    "[SATENDER KUMAR ANTIL v. CENTRAL BUREAU OF INVESTIGATION & ANR., 2022 INSC 690, para 25]",
    "25. Sections 41 and 41A are facets of Article 21, as held in Arnesh Kumar v. State of "
    "Bihar, (2014) 8 SCC 273: a police officer must be satisfied that arrest is necessary.",
)


@pytest.mark.parametrize(
    ("claim", "names"),
    [
        ("In Arnesh Kumar v. State of Bihar, arrest must be necessary.", [{"arnesh", "kumar"}]),
        ("In State of Bihar v. Arnesh Kumar, it was held so.", [{"arnesh", "kumar"}]),
        ("The court in Palvinder Kaur (supra) and Hanumant (supra) held so.",
         [{"palvinder", "kaur"}, {"hanumant"}]),
        ("As the Sabarimala case shows, faith matters.", [{"sabarimala"}]),
        ("The court held that bail is the rule.", []),
    ],
)  # fmt: skip
def test_case_names_are_found_in_claims(claim: str, names: list[set[str]]) -> None:
    assert named_cases(claim) == names


def test_crediting_a_rule_to_cases_the_paragraph_distinguishes_fails() -> None:
    claim = (
        "The court in Palvinder Kaur (supra) and Hanumant (supra) held that in a criminal "
        "trial, credible evidence of even hostile witnesses can form the basis of conviction."
    )

    assert case_problem(claim, [KARAN_SINGH]) == (
        "the cited paragraph distinguishes or sets aside kaur palvinder"
    )


def test_crediting_it_to_the_case_the_paragraph_relies_on_passes() -> None:
    claim = "In Mrinal Das v. State of Tripura, hostile witnesses' evidence was held enough."

    assert case_problem(claim, [KARAN_SINGH]) is None


def test_saying_the_case_was_distinguished_is_fine() -> None:
    claim = "The court found Palvinder Kaur (supra) distinguishable on facts."

    assert case_problem(claim, [KARAN_SINGH]) is None


def test_a_misspelt_name_in_the_report_still_matches() -> None:
    # "Hanumant" in the claim, "Hamunant" in the judgment
    assert case_problem("Hanumant (supra) was distinguished.", [KARAN_SINGH]) is None


def test_a_case_the_paragraph_never_mentions_fails() -> None:
    claim = "In Lalita Kumari v. Government of U.P., arrest must be necessary."

    assert case_problem(claim, [ARNESH]) == (
        "names a case the cited paragraph doesn't mention (kumari lalita)"
    )


def test_the_cited_judgments_own_title_counts_as_mentioned() -> None:
    claim = (
        "In Satender Kumar Antil v. CBI, Sections 41 and 41A were held to be facets of Article 21."
    )

    assert case_problem(claim, [ARNESH]) is None


def test_the_verifier_removes_a_misattributed_sentence_before_nli() -> None:
    nli = OverlapNLI()
    draft = (
        "The court in Palvinder Kaur (supra) and Hanumant (supra) held that credible evidence "
        "of even hostile witnesses can form the basis of conviction [S1]. In Mrinal Das v. "
        "State of Tripura, credible evidence of even hostile witnesses can form the basis "
        "of conviction [S1]."
    )

    result = Verifier(nli).verify(draft, [KARAN_SINGH], FakeProvider([]))

    assert result.text.startswith("In Mrinal Das v. State of Tripura")
    assert "Palvinder" not in result.text
    assert result.checks[0].method == "case"
    assert not result.checks[0].supported


@pytest.mark.parametrize(
    ("claim", "names"),
    [
        ("The court in Palvinder Kaur and Hanumant held that hostile evidence counts.",
         [{"palvinder", "kaur"}, {"hanumant"}]),
        ("In Mrinal Das, the court observed that hostile evidence counts.", [{"mrinal", "das"}]),
        ("In Delhi, the police arrested him.", []),  # a place, not credited with a holding
        ("The court in Section 41 held so.", []),  # a provision, not a case
    ],
)  # fmt: skip
def test_cases_credited_after_in_are_found(claim: str, names: list[set[str]]) -> None:
    assert named_cases(claim) == names


def test_the_sentence_from_the_real_run_is_caught() -> None:
    # c05 with qwen2.5:3b, after #65: no "(supra)", no "v.", just "the court in ... held"
    claim = (
        "The court in Palvinder Kaur and Hanumant held that in a criminal trial, credible "
        "evidence of even hostile witnesses can form the basis of conviction."
    )

    assert case_problem(claim, [KARAN_SINGH]) is not None
