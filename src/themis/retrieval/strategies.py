"""Build a retriever by name, so the CLI, the API and the evals (#16) agree on what
"fulltext", "vector", "hybrid" and "hybrid-rerank" mean.

Reranking is switched off by choosing ``hybrid`` instead of ``hybrid-rerank``.
"""

from __future__ import annotations

from collections.abc import Callable

from themis.config import Settings
from themis.embedding.base import Embedder
from themis.retrieval.base import Retriever
from themis.retrieval.fulltext import FullTextRetriever
from themis.retrieval.hybrid import HybridRetriever
from themis.retrieval.rerank import RerankedRetriever, Reranker
from themis.retrieval.vector import VectorRetriever

STRATEGIES = ("fulltext", "vector", "hybrid", "hybrid-rerank")


def local_embedder(settings: Settings) -> Embedder:
    # Imported here: loading ONNX Runtime is slow and full-text search doesn't need it.
    from themis.embedding.local import LocalEmbedder

    return LocalEmbedder(
        settings.embedding_model,
        settings.data_dir / "models",
        threads=settings.embedding_threads,
    )


def local_reranker(settings: Settings) -> Reranker:
    from themis.retrieval.cross_encoder import LocalReranker

    return LocalReranker(
        settings.rerank_model,
        settings.data_dir / "models",
        max_tokens=settings.rerank_max_tokens,
        threads=settings.embedding_threads,
    )


def build_retriever(
    name: str,
    settings: Settings,
    embedder: Callable[[Settings], Embedder] = local_embedder,
    reranker: Callable[[Settings], Reranker] = local_reranker,
) -> Retriever:
    """The retriever called ``name``. Models are loaded only if needed."""
    if name == "fulltext":
        return FullTextRetriever()
    if name == "vector":
        return VectorRetriever(embedder(settings))
    if name in ("hybrid", "hybrid-rerank"):
        hybrid = HybridRetriever([FullTextRetriever(), VectorRetriever(embedder(settings))])
        if name == "hybrid":
            return hybrid
        return RerankedRetriever(
            hybrid,
            reranker(settings),
            depth=settings.rerank_depth,
            budget_ms=settings.rerank_budget_ms,
        )
    msg = f"unknown retrieval strategy {name!r}; known: {', '.join(STRATEGIES)}"
    raise ValueError(msg)
