"""Build a retriever by name, so the CLI, the API and the evals (#16) agree on what
"fulltext", "vector" and "hybrid" mean."""

from __future__ import annotations

from collections.abc import Callable

from themis.config import Settings
from themis.embedding.base import Embedder
from themis.retrieval.base import Retriever
from themis.retrieval.fulltext import FullTextRetriever
from themis.retrieval.hybrid import HybridRetriever
from themis.retrieval.vector import VectorRetriever

STRATEGIES = ("fulltext", "vector", "hybrid")


def local_embedder(settings: Settings) -> Embedder:
    # Imported here: loading ONNX Runtime is slow and full-text search doesn't need it.
    from themis.embedding.local import LocalEmbedder

    return LocalEmbedder(
        settings.embedding_model,
        settings.data_dir / "models",
        threads=settings.embedding_threads,
    )


def build_retriever(
    name: str,
    settings: Settings,
    embedder: Callable[[Settings], Embedder] = local_embedder,
) -> Retriever:
    """The retriever called ``name``. The embedding model is loaded only if needed."""
    if name == "fulltext":
        return FullTextRetriever()
    if name == "vector":
        return VectorRetriever(embedder(settings))
    if name == "hybrid":
        return HybridRetriever([FullTextRetriever(), VectorRetriever(embedder(settings))])
    msg = f"unknown retrieval strategy {name!r}; known: {', '.join(STRATEGIES)}"
    raise ValueError(msg)
