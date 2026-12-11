"""Claims credited to the wrong case, or to a case the source never mentions (#67)."""

import pytest

from tests.fakes import OverlapNLI
from themis.agent.state import Passage
from themis.llm.fake import FakeProvider
from themis.verify.cases import case_problem, citation_problem, named_cases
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


# #98: the paragraph from t10 (recite-v2), which gives its cases' AIR citations.
RES_JUDICATA = Passage(
    3,
    "[SATHYANATH & ANR. v. SAROJAMANI, 2022 INSC 529, para 28]",
    "28. b) In Mohanlal Goenka v. Benoy Kishna Mukherjee (AIR 1953 SC 65), the second round "
    "of litigation was in respect of the same property. c) In State of West Bengal v. Hemant "
    "Kumar Bhattacharjee (AIR 1966 SC 1061), the issue related to the Special Court. See also "
    "(1992) 1 SCC 474 and [1967] 2 S.C.R. 762.",
)


@pytest.mark.parametrize(
    "claim",
    [
        "In Mohanlal Goenka v. Benoy Kishna Mukherjee (AIR 1953 SC 65), an erroneous decision "
        "operates as res judicata.",
        "Sathyanath v. Sarojamani, 2022 INSC 529, applied res judicata to writ proceedings.",
        "The court relied on Paniben v. State of Gujarat, (1992) 1 SCC 474.",
        "The court relied on Paniben v. State of Gujarat, 1992 SCC 474.",  # no volume
        "The court relied on Paniben v. State of Gujarat, (1992) 1 SCC (Cri) 474.",
        "Golak Nath v. State of Punjab (1967) 2 SCR 762 introduced prospective overruling.",
        "An erroneous decision on a question of law operates as res judicata.",  # none written
    ],
)
def test_a_citation_the_paragraph_or_its_title_gives_passes(claim: str) -> None:
    assert citation_problem(claim, [RES_JUDICATA]) is None


@pytest.mark.parametrize(
    ("claim", "shown"),
    [
        # the issue's sentence: Munnu Raja is a 1975 decision, not 1992 SCC 474's
        ("The court referred to [Munnu Raja & Anr. v. State of M.P., 1976 SCC 474].",
         "1976 SCC 474"),
        # baseline-v1 c03: the paragraph gives AIR 1967 SC 1643, the draft wrote SCC
        ("Golak Nath & Ors. v. State of Punjab & Anr., (1967) 1 SCC 1643.", "(1967) 1 SCC 1643"),
        ("In Mohanlal Goenka (AIR 1953 SC 66), the court held so.", "AIR 1953 SC 66"),
        ("Sathyanath v. Sarojamani, 2022 INSC 530, applied it.", "2022 INSC 530"),
    ],
)  # fmt: skip
def test_a_citation_the_paragraph_doesnt_give_fails(claim: str, shown: str) -> None:
    problem = citation_problem(claim, [RES_JUDICATA])

    assert problem is not None
    assert shown in problem


def test_a_citation_given_by_another_paragraph_fails_against_this_one() -> None:
    # recite-v2 t10: the citation is right, but it's in [S1] and the sentence cites [S2]
    other = Passage(4, "[SATHYANATH & ANR. v. SAROJAMANI, 2022 INSC 529, para 30]", "30. No.")
    claim = "In Mohanlal Goenka v. Benoy Kishna Mukherjee (AIR 1953 SC 65), it was held so."

    assert citation_problem(claim, [other]) is not None
    assert citation_problem(claim, [other, RES_JUDICATA]) is None  # cited together


def test_the_verifier_removes_a_sentence_with_a_wrong_citation_before_nli() -> None:
    nli = OverlapNLI()
    draft = (
        "In Mohanlal Goenka v. Benoy Kishna Mukherjee (AIR 1953 SC 99), the second round of "
        "litigation was in respect of the same property [S1]. In Mohanlal Goenka v. Benoy "
        "Kishna Mukherjee (AIR 1953 SC 65), the second round of litigation was in respect of "
        "the same property [S1]."
    )

    result = Verifier(nli).verify(draft, [RES_JUDICATA], FakeProvider([]))

    assert "SC 99" not in result.text
    assert "AIR 1953 SC 65" in result.text
    assert result.checks[0].method == "case"
    assert "AIR 1953 SC 99" in result.checks[0].reason


def test_the_sentence_from_the_issue_is_caught() -> None:
    # the demo answer in #98: the paragraph names both cases but gives their reports only
    # as footnote numbers, so "1992 SCC 474" is the model's own
    paragraph = Passage(
        7,
        "[A v. B, 2022 INSC 1, para 14]",
        "14. In Paniben (Smt.) v. State of Gujarat16, on examining the entire conspectus of the "
        "law on the principles governing dying declaration, this Court had concluded thus : "
        "(i) There is neither rule of law nor of prudence that dying declaration cannot be "
        "acted upon without corroboration. (Munnu Raja v. State of M.P.17 )",
    )
    claim = (
        "The court referred to the decisions in [Munnu Raja & Anr. v. State of M.P., 1992 SCC "
        "474] and [Paniben v. State of Gujarat, 1992 SCC 474]."
    )

    assert citation_problem(claim, [paragraph]) == (
        "writes a citation the cited paragraph doesn't give (1992 SCC 474)"
    )
    assert case_problem("The court referred to Munnu Raja v. State of M.P.", [paragraph]) is None
