"""Local embedding models, run with fastembed (ONNX Runtime on CPU; no API, no cost).

Importing this module loads ONNX Runtime, so it's imported only when a model is needed.
Model files are downloaded from Hugging Face on first use and cached under
``<data_dir>/models``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding
from tokenizers import Tokenizer

from themis.embedding.base import Span, Vectors

# The model's own special tokens ([CLS] and [SEP]) take two of its input positions.
SPECIAL_TOKENS = 2


@dataclass(frozen=True, slots=True)
class ModelSpec:
    name: str
    dim: int
    max_input_tokens: int
    query_prefix: str = ""


# Models Themis knows how to use. #16 compares them on the retrieval eval set.
MODELS = {
    spec.name: spec
    for spec in (
        ModelSpec(
            "BAAI/bge-small-en-v1.5",
            384,
            512,
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
        ModelSpec(
            "BAAI/bge-base-en-v1.5",
            768,
            512,
            query_prefix="Represent this sentence for searching relevant passages: ",
        ),
    )
}


class LocalEmbedder:
    """An ``Embedder`` backed by a fastembed ONNX model."""

    def __init__(
        self,
        model: str,
        cache_dir: Path,
        batch_size: int = 16,
        threads: int | None = None,
    ) -> None:
        if model not in MODELS:
            msg = f"unknown embedding model {model!r}; known: {', '.join(MODELS)}"
            raise ValueError(msg)
        self._spec = MODELS[model]
        self._batch_size = batch_size
        self._model = TextEmbedding(model, cache_dir=str(cache_dir), threads=threads)
        # A copy of the model's tokenizer that neither truncates nor pads, for planning
        # windows. The model's own tokenizer pads each batch to its longest input.
        tokenizer = self._model.model.tokenizer  # type: ignore[attr-defined]
        self._counter = Tokenizer.from_str(tokenizer.to_str())
        self._counter.no_truncation()
        self._counter.no_padding()

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def dim(self) -> int:
        return self._spec.dim

    @property
    def max_tokens(self) -> int:
        return self._spec.max_input_tokens - SPECIAL_TOKENS

    def token_spans(self, texts: Sequence[str]) -> list[list[Span]]:
        encodings = self._counter.encode_batch(list(texts), add_special_tokens=False)
        return [list(encoding.offsets) for encoding in encodings]

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        rows = self._model.embed(list(texts), batch_size=self._batch_size)
        return np.asarray(list(rows), dtype=np.float32)

    def embed_query(self, text: str) -> Vectors:
        return self.embed_documents([self._spec.query_prefix + text])
