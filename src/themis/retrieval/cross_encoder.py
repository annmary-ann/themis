"""Local cross-encoder rerankers, run with fastembed (ONNX Runtime on CPU; no API, no cost).

Importing this module loads ONNX Runtime, so it is imported only when reranking is
asked for. Model files are downloaded on first use and cached under ``<data_dir>/models``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fastembed.rerank.cross_encoder import TextCrossEncoder

# Models Themis knows. Measured on 50 random 2022 court paragraphs, CPU, 8 threads: see
# ADR-0012. MiniLM-L-6 scores 50 in ~1.5 s (cut to 256 tokens, one at a time).
MODELS = (
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "Xenova/ms-marco-MiniLM-L-12-v2",
    "jinaai/jina-reranker-v1-tiny-en",
    "jinaai/jina-reranker-v1-turbo-en",
    "BAAI/bge-reranker-base",
)


# Generous: English legal text averages ~4-5 characters per wordpiece token.
CHARS_PER_TOKEN = 10


class LocalReranker:
    """A ``Reranker`` backed by a fastembed cross-encoder."""

    def __init__(
        self,
        model: str,
        cache_dir: Path,
        max_tokens: int = 256,
        threads: int | None = None,
    ) -> None:
        if model not in MODELS:
            msg = f"unknown reranker model {model!r}; known: {', '.join(MODELS)}"
            raise ValueError(msg)
        self._name = model
        self._model = TextCrossEncoder(model, cache_dir=str(cache_dir), threads=threads)
        # Question and paragraph together are cut to max_tokens, longest first, so a long
        # paragraph loses its end and the short question stays whole. Cost grows with
        # length; most court paragraphs (median ~160 tokens) fit whole.
        tokenizer = self._model.model.tokenizer  # type: ignore[attr-defined]
        tokenizer.enable_truncation(max_length=max_tokens)
        # The tokenizer reads the whole text before cutting it, and a few "paragraphs" are
        # most of a judgment (up to 200k words): 1.5 s to tokenize one. Cut by characters
        # first. A token is very rarely longer than CHARS_PER_TOKEN characters, so this
        # leaves the token limit to do the real cut.
        self._max_chars = max_tokens * CHARS_PER_TOKEN

    @property
    def name(self) -> str:
        return self._name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        # One text per model call: a batch is padded to its longest text, and court
        # paragraphs vary so much in length that batching was slower (2.6 s vs 1.5 s for 50).
        cut = [t[: self._max_chars] for t in texts]
        return [float(s) for s in self._model.rerank(query, cut, batch_size=1)]
