import pytest

from tests.fakes import HashEmbedder, OverlapReranker
from themis.cli import SEARCH_STRATEGIES
from themis.config import Settings
from themis.embedding.base import Embedder
from themis.retrieval.fulltext import FullTextRetriever
from themis.retrieval.hybrid import HybridRetriever
from themis.retrieval.rerank import RerankedRetriever, Reranker
from themis.retrieval.strategies import STRATEGIES, build_retriever
from themis.retrieval.vector import VectorRetriever


class Loader:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, settings: Settings) -> Embedder:
        self.calls += 1
        return HashEmbedder(name=settings.embedding_model)


def test_fulltext_loads_no_model() -> None:
    loader = Loader()

    assert isinstance(build_retriever("fulltext", Settings(), loader), FullTextRetriever)
    assert loader.calls == 0


def test_vector_uses_the_configured_model() -> None:
    loader = Loader()

    retriever = build_retriever("vector", Settings(), loader)

    assert isinstance(retriever, VectorRetriever)
    assert retriever.model == Settings().embedding_model
    assert loader.calls == 1


def test_hybrid_combines_both() -> None:
    retriever = build_retriever("hybrid", Settings(), Loader())

    assert isinstance(retriever, HybridRetriever)
    assert retriever.name == "hybrid"


def fake_reranker(settings: Settings) -> Reranker:  # noqa: ARG001
    return OverlapReranker()


def test_every_strategy_builds_and_names_itself() -> None:
    for name in STRATEGIES:
        assert build_retriever(name, Settings(), Loader(), fake_reranker).name == name


def test_hybrid_rerank_wraps_hybrid_with_the_configured_depth_and_budget() -> None:
    settings = Settings(rerank_depth=30, rerank_budget_ms=500)

    retriever = build_retriever("hybrid-rerank", settings, Loader(), fake_reranker)

    assert isinstance(retriever, RerankedRetriever)
    assert isinstance(retriever._base, HybridRetriever)
    assert (retriever._depth, retriever._budget_ms) == (30, 500)


def test_hybrid_loads_no_reranker() -> None:
    def refuse(settings: Settings) -> Reranker:
        raise AssertionError(settings)

    assert build_retriever("hybrid", Settings(), Loader(), refuse).name == "hybrid"


def test_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="unknown retrieval strategy"):
        build_retriever("bm25", Settings(), Loader())


def test_cli_offers_exactly_the_strategies() -> None:
    assert SEARCH_STRATEGIES == STRATEGIES


def test_settings_offer_exactly_the_strategies() -> None:
    from typing import get_args

    from themis.config import SearchStrategy

    assert get_args(SearchStrategy) == STRATEGIES
