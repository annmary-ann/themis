import numpy as np
import pytest

from tests.fakes import HashEmbedder
from themis.embedding.base import Embedder, plan_windows
from themis.embedding.store import vector_literal


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


def windows_for(text: str, max_tokens: int, overlap: int) -> list[tuple[int, int, int]]:
    spans = HashEmbedder().token_spans([text])[0]
    return [
        (w.index, w.tokens, len(text[w.char_start : w.char_end].split()))
        for w in plan_windows(len(text), spans, max_tokens, overlap)
    ]


def test_a_text_that_fits_is_one_window_covering_all_of_it() -> None:
    text = "  Leave granted.  "
    spans = HashEmbedder().token_spans([text])[0]

    (window,) = plan_windows(len(text), spans, max_tokens=10, overlap=2)

    assert (window.index, window.char_start, window.char_end, window.tokens) == (0, 0, 18, 2)


def test_exactly_max_tokens_is_still_one_window() -> None:
    assert windows_for(words(10), max_tokens=10, overlap=3) == [(0, 10, 10)]


def test_long_text_is_cut_into_full_overlapping_windows() -> None:
    text = words(25)

    windows = plan_windows(len(text), HashEmbedder().token_spans([text])[0], 10, 3)
    pieces = [text[w.char_start : w.char_end].split() for w in windows]

    # Steps of 7 tokens; the last window is aligned to the end, so it's full-sized too.
    assert [p[0] for p in pieces] == ["w0", "w7", "w14", "w15"]
    assert all(len(p) == 10 for p in pieces)
    assert pieces[-1][-1] == "w24"
    assert [w.index for w in windows] == [0, 1, 2, 3]


def test_every_token_is_in_some_window() -> None:
    text = words(1000)
    windows = plan_windows(len(text), HashEmbedder().token_spans([text])[0], 510, 64)

    covered = {tok for w in windows for tok in text[w.char_start : w.char_end].split()}

    assert covered == set(text.split())
    assert len(windows) == 3


def test_overlap_must_be_smaller_than_the_window() -> None:
    with pytest.raises(ValueError, match="larger than overlap"):
        plan_windows(100, [(0, 1)] * 20, max_tokens=8, overlap=8)


def test_hash_embedder_satisfies_the_protocol() -> None:
    embedder: Embedder = HashEmbedder(dim=4)

    vectors = embedder.embed_documents(["a", "b", "a"])

    assert vectors.shape == (3, 4)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=1e-6)
    np.testing.assert_array_equal(vectors[0], vectors[2])
    np.testing.assert_array_equal(embedder.embed_query("a")[0], vectors[0])


def test_vector_literal() -> None:
    assert vector_literal(np.array([[0.5, -1.0, 0.25]], dtype=np.float32)) == "[0.5,-1,0.25]"
