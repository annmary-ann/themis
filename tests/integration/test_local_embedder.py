"""The real embedding model. Downloads ~70 MB on first run, so it's opt-in.

Run with THEMIS_RUN_MODEL=1 (in Linux; ONNX Runtime may be blocked on some Windows
machines). THEMIS_DATA_DIR/models is used as the model cache.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from themis.embedding.base import plan_windows
from themis.embedding.local import LocalEmbedder

pytestmark = pytest.mark.skipif(
    os.environ.get("THEMIS_RUN_MODEL") != "1", reason="set THEMIS_RUN_MODEL=1 to load the model"
)

BAIL = (
    "The appellant has been in custody for over three years and the trial has not begun. "
    "Bail is the rule and jail the exception, and prolonged incarceration of an undertrial "
    "violates the right to personal liberty under Article 21."
)
LAND = (
    "The sale deed was executed without the consent of the co-owners, and the partition suit "
    "concerning the ancestral property remains pending before the civil court."
)


@pytest.fixture(scope="module")
def embedder() -> LocalEmbedder:
    cache = Path(os.environ.get("THEMIS_DATA_DIR", "data")) / "models"
    return LocalEmbedder("BAAI/bge-small-en-v1.5", cache)


def test_vectors_are_normalised_and_the_right_size(embedder: LocalEmbedder) -> None:
    vectors = embedder.embed_documents([BAIL, LAND])

    assert vectors.shape == (2, 384)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-4)


def test_query_is_closer_to_the_relevant_paragraph(embedder: LocalEmbedder) -> None:
    query = embedder.embed_query("bail for an undertrial held for years without trial")[0]
    bail, land = embedder.embed_documents([BAIL, LAND])

    assert float(query @ bail) > float(query @ land) + 0.1


def test_batching_and_padding_do_not_change_vectors(embedder: LocalEmbedder) -> None:
    alone = embedder.embed_documents([LAND])[0]
    padded = embedder.embed_documents([LAND, BAIL * 3])[0]  # padded to the longer text

    assert float(alone @ padded) > 0.9999


def test_every_window_fits_the_model(embedder: LocalEmbedder) -> None:
    long = " ".join([BAIL, LAND] * 25)  # ~1,500 tokens
    (spans,) = embedder.token_spans([long])
    windows = plan_windows(len(long), spans, embedder.max_tokens)

    # What the model will see: each window re-tokenised, with its [CLS] and [SEP].
    counter = embedder._counter
    lengths = [len(counter.encode(long[w.char_start : w.char_end]).ids) for w in windows]

    assert len(windows) > 2
    assert all(n <= 512 for n in lengths)  # nothing is truncated
    assert min(lengths) >= 500  # windows are full, not short tails
