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


def test_the_verifier_keeps_the_real_citation_and_drops_the_fake(nli: OnnxNLI) -> None:
    source = Passage(1, "[A v. State, 2022 INSC 1, para 20]", ARREST)
    draft = (
        "The police can arrest someone without a warrant [S1]. "
        "The court awarded the appellant ten lakh rupees in compensation [S1]."
    )

    result = Verifier(nli).verify(draft, [source], FakeProvider([]))

    assert result.text == "The police can arrest someone without a warrant [S1]."
