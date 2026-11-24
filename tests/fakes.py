"""Test doubles shared across unit and integration tests."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence

import numpy as np

from themis.embedding.base import Span, Vectors
from themis.verify.nli import Entailment

_WORD = re.compile(r"\S+")


class HashEmbedder:
    """An ``Embedder`` without a model: one token per word, vectors derived from a hash.

    Equal texts get equal vectors, so a query identical to a stored text is its nearest
    neighbour at distance 0. Every call is recorded for assertions.
    """

    def __init__(
        self, name: str = "test/hash", dim: int = 8, max_tokens: int = 20, batch_size: int = 4
    ) -> None:
        self.name = name
        self.dim = dim
        self.max_tokens = max_tokens
        self.batch_size = batch_size
        self.batches: list[list[str]] = []

    def token_spans(self, texts: Sequence[str]) -> list[list[Span]]:
        return [[m.span() for m in _WORD.finditer(t)] for t in texts]

    def _vector(self, text: str) -> Vectors:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
        vector = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        for begin in range(0, len(texts), self.batch_size):
            self.batches.append(list(texts[begin : begin + self.batch_size]))
        rows = [self._vector(t) for t in texts]
        return np.array(rows, dtype=np.float32).reshape(len(texts), self.dim)

    def embed_query(self, text: str) -> Vectors:
        return self._vector(text).reshape(1, self.dim)


class OverlapReranker:
    """A ``Reranker`` without a model: the score is how many query words a text contains.

    Every call is recorded, so tests can see what was scored and in which batches.
    """

    name = "test/overlap"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append(list(texts))
        words = set(query.lower().split())
        return [float(len(words & set(t.lower().rstrip(".").split()))) for t in texts]


_STOP = (
    "a", "an", "the", "of", "to", "for", "in", "on", "by", "with", "and", "or", "but", "is",
    "are", "was", "be", "been", "it", "its", "that", "this", "may", "can", "must", "shall",
    "which", "who",
)  # fmt: skip


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP}


class OverlapNLI:
    """An ``NLIModel`` without a model: entailment is the share of the hypothesis's
    content words that appear in the premise. A sentence copied from its paragraph
    scores 1.0; one about something else scores near 0. Every pair is recorded."""

    name = "test/overlap-nli"

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def score(self, pairs: Sequence[tuple[str, str]]) -> list[Entailment]:
        self.pairs.extend(pairs)
        results = []
        for premise, hypothesis in pairs:
            words = content_words(hypothesis)
            share = len(words & content_words(premise)) / len(words) if words else 0.0
            results.append(Entailment(share, 1 - share, 0.0))
        return results
