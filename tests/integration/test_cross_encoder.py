"""The real reranker model. Downloads ~80 MB on first run, so it's opt-in.

Run with THEMIS_RUN_MODEL=1 (in Linux; ONNX Runtime may be blocked on some Windows
machines). THEMIS_DATA_DIR/models is used as the model cache.
"""

import os
import time
from pathlib import Path

import pytest

from themis.retrieval.cross_encoder import LocalReranker

pytestmark = pytest.mark.skipif(
    os.environ.get("THEMIS_RUN_MODEL") != "1", reason="set THEMIS_RUN_MODEL=1 to load the model"
)

ARREST = (
    "Section 41 of the Code permits a police officer to arrest a person without a warrant "
    "when there is a reasonable complaint that the person has committed a cognizable offence."
)
COSTS = "The appeal is dismissed with costs, which shall be paid to the respondent within weeks."


@pytest.fixture(scope="module")
def reranker() -> LocalReranker:
    cache = Path(os.environ.get("THEMIS_DATA_DIR", "data")) / "models"
    return LocalReranker("Xenova/ms-marco-MiniLM-L-6-v2", cache, max_tokens=64)


def test_relevant_paragraph_scores_higher(reranker: LocalReranker) -> None:
    scores = reranker.score("can the police arrest someone without a warrant", [COSTS, ARREST])

    assert scores[1] > scores[0]


def test_long_text_is_cut_not_rejected(reranker: LocalReranker) -> None:
    long = " ".join([ARREST] * 40)  # far past 64 tokens

    assert len(reranker.score("arrest without warrant", [long, ARREST])) == 2


def test_huge_text_is_cut_before_tokenizing(reranker: LocalReranker) -> None:
    huge = " ".join([ARREST] * 20_000)  # ~500k words, like the worst split judgments
    started = time.perf_counter()

    scores = reranker.score("arrest without warrant", [huge, ARREST])

    assert (time.perf_counter() - started) < 1.0
    assert scores[0] == pytest.approx(
        reranker.score("arrest without warrant", [ARREST])[0], abs=0.5
    )


def test_empty_input(reranker: LocalReranker) -> None:
    assert reranker.score("anything", []) == []


def test_unknown_model_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown reranker model"):
        LocalReranker("someone/else", Path("unused"))
