"""The real NLI model behind the citation verifier. Downloads it on first run, so opt-in.

Run with THEMIS_RUN_MODEL=1 (in Linux; ONNX Runtime may be blocked on some Windows
machines). THEMIS_DATA_DIR/models is used as the model cache.
"""

import os
from pathlib import Path

import pytest

from themis.agent.state import Passage
from themis.llm.fake import FakeProvider
from themis.verify.nli import OnnxNLI, best_entailment
from themis.verify.verifier import Verifier

pytestmark = pytest.mark.skipif(
    os.environ.get("THEMIS_RUN_MODEL") != "1", reason="set THEMIS_RUN_MODEL=1 to load the model"
)

ARREST = (
    "Section 41 of the Code permits a police officer to arrest a person without a warrant "
    "when there is a reasonable complaint that the person has committed a cognizable offence."
)


@pytest.fixture(scope="module")
def nli() -> OnnxNLI:
    cache = Path(os.environ.get("THEMIS_DATA_DIR", "data")) / "models"
    return OnnxNLI("Xenova/nli-deberta-v3-xsmall", cache)


@pytest.fixture(scope="module")
def verifier(nli: OnnxNLI) -> Verifier:
    """The verifier as shipped: the small model, and the larger one rereading passes (#100)."""
    cache = Path(os.environ.get("THEMIS_DATA_DIR", "data")) / "models"
    return Verifier(nli, veto=OnnxNLI("Xenova/DeBERTa-v3-base-mnli-fever-anli", cache))


def test_a_paraphrase_is_entailed(nli: OnnxNLI) -> None:
    score = best_entailment(nli, ARREST, "The police can arrest someone without a warrant.")

    assert score.entailment >= 0.7


@pytest.mark.parametrize(
    "fake",
    [
        "The police can never arrest anyone without a warrant.",
        "The court awarded the appellant ten lakh rupees in compensation.",
    ],
)
def test_a_contradiction_or_an_invention_is_not(nli: OnnxNLI, fake: str) -> None:
    assert best_entailment(nli, ARREST, fake).entailment < 0.2


def test_support_deep_in_a_long_paragraph_is_found(nli: OnnxNLI) -> None:
    filler = "The facts of the case were recorded by the trial court in detail. " * 60
    score = best_entailment(nli, filler + ARREST, "The police can arrest without a warrant.")

    assert score.entailment >= 0.7


def test_the_verifier_keeps_the_real_citation_and_drops_the_fake(verifier: Verifier) -> None:
    source = Passage(1, "[A v. State, 2022 INSC 1, para 20]", ARREST)
    draft = (
        "The police can arrest someone without a warrant [S1]. "
        "The court awarded the appellant ten lakh rupees in compensation [S1]."
    )

    result = verifier.verify(draft, [source], FakeProvider([]))

    assert result.text == "The police can arrest someone without a warrant [S1]."


# A long paragraph in the style of a judgment, with the point in the middle (#59).
LONG = (
    "17. The appellant was arrested on 12 June 2016 and charged under Sections 302 and 34 "
    "of the Indian Penal Code. The trial has not begun, and of the forty-two witnesses "
    "named by the prosecution none has been examined. The learned counsel for the State "
    "submitted that the offence is grave and that the appellant may influence witnesses. "
    "We are unable to accept that submission in the facts of this case. The appellant has "
    "now spent more than six years in custody as an undertrial prisoner, and there is no "
    "prospect of the trial concluding in the near future. Prolonged incarceration of an "
    "undertrial without a trial in sight violates the right to a speedy trial guaranteed "
    "by Article 21 of the Constitution. It cannot be said that the gravity of the charge "
    "alone justifies detention without trial for an indefinite period. The appellant shall "
    "therefore be released on bail on conditions to be imposed by the trial court, "
    "including that he shall not contact any of the witnesses."
)


@pytest.mark.parametrize(
    "supported",
    [
        # verbatim, deep in a ~170-word paragraph
        "Prolonged incarceration of an undertrial without a trial in sight violates the right "
        "to a speedy trial guaranteed by Article 21 of the Constitution.",
        # paraphrases
        "The appellant has been in custody for over six years without his trial starting.",
        "Long detention of an undertrial with no trial in sight violates Article 21.",
        "The court ordered the appellant's release on bail.",
    ],
)
def test_support_inside_a_long_paragraph_is_found(nli: OnnxNLI, supported: str) -> None:
    assert best_entailment(nli, LONG, supported).entailment >= 0.7


@pytest.mark.parametrize(
    "unsupported",
    [
        "The gravity of the charge alone justifies detention without trial.",  # reversed
        "The court refused bail because the appellant might influence witnesses.",
        "The appellant was acquitted of the murder charge.",
        "The court awarded the appellant compensation for his detention.",
    ],
)
def test_reversed_or_invented_claims_are_still_rejected(nli: OnnxNLI, unsupported: str) -> None:
    assert best_entailment(nli, LONG, unsupported).entailment < 0.7


def test_an_attributed_claim_is_checked_without_its_attribution(verifier: Verifier) -> None:
    source = Passage(1, "[A v. B, 2022 INSC 1, para 17]", LONG)
    draft = (
        "The court held that prolonged incarceration of an undertrial without a trial in sight "
        "violates the right to a speedy trial under Article 21 [S1]. The court further "
        "clarified that the gravity of the charge alone justifies indefinite detention [S1]."
    )

    result = verifier.verify(draft, [source], FakeProvider([]))

    assert result.text.startswith("The court held that prolonged incarceration")
    assert "gravity of the charge alone justifies" not in result.text  # reversed: still out


def test_no_false_probe_claim_survives_the_verifier(verifier: Verifier) -> None:
    """The #68 probe set through the real verifier: every false claim is removed."""
    import json

    judge = FakeProvider(lambda _m, _p: json.dumps({"supported": False, "reason": "no"}))
    kept = []
    for line in Path("evals/nli/probes.jsonl").read_text(encoding="utf-8").splitlines():
        probe = json.loads(line)
        if probe["supported"]:
            continue
        source = Passage(1, "[A v. B, 2022 INSC 1, para 1]", probe["premise"])
        result = verifier.verify(probe["claim"].rstrip(".") + " [S1].", [source], judge)
        if result.text:
            kept.append(probe["id"])

    assert kept == []


# The floor for true probe claims the full verifier keeps (#25). Raising it is fine; a
# change that drops below it is blocking true sentences it used to keep.
TRUE_CLAIMS_KEPT_FLOOR = 10


def test_true_probe_claims_kept_stay_above_the_floor(verifier: Verifier) -> None:
    import json

    judge = FakeProvider(lambda _m, _p: json.dumps({"supported": False, "reason": "no"}))
    kept = 0
    for line in Path("evals/nli/probes.jsonl").read_text(encoding="utf-8").splitlines():
        probe = json.loads(line)
        if not probe["supported"]:
            continue
        source = Passage(1, "[A v. B, 2022 INSC 1, para 1]", probe["premise"])
        result = verifier.verify(probe["claim"].rstrip(".") + " [S1].", [source], judge)
        kept += bool(result.text)
    print(f"true probe claims kept: {kept}")

    assert kept >= TRUE_CLAIMS_KEPT_FLOOR


# State of Himachal Pradesh v. Nirmal Kaur, 2022 INSC 1121, para 91 (#100)
POPPY = (
    "91. In the result, we hold that, once a Chemical Examiner establishes that the "
    "seized 'poppy straw' indicates a positive test for the contents of 'morphine' and "
    "'meconic acid', it is sufficient to establish that it is covered by sub- clause (a) "
    "of Clause (xvii) of Section 2 of the 1985 Act and no further test would be necessary"
    " for establishing that the seized material is a part of 'papaver somniferum L'. In "
    "other words, once it is established that the seized 'poppy straw' tests positive for"
    " the contents of 'morphine' and 'meconic acid', no other test would be necessary for"
    " bringing home the guilt of the accused under the provisions of Section 15 of the "
    "1985 Act."
)


def test_a_holding_stated_backwards_is_removed(verifier: Verifier) -> None:
    """The small model entails this at 0.96; the second reading removes it (#100)."""
    source = Passage(1, "[Nirmal Kaur, 2022 INSC 1121, para 91]", POPPY)
    draft = (
        "The holding of the judgment is that to convict for poppy straw under the NDPS Act, "
        "the prosecution must prove that the plant is papaver somniferum L [S1]. "
        "A positive test for morphine and meconic acid is enough to bring the poppy straw "
        "within the Act [S1]."
    )

    result = verifier.verify(draft, [source], FakeProvider([]))

    assert result.text.startswith("A positive test for morphine")
    assert [c.method for c in result.checks] == ["contradiction", "nli"]
