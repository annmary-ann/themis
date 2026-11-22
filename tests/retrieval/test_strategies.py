import pytest

from tests.fakes import HashEmbedder
from themis.cli import SEARCH_STRATEGIES
from themis.config import Settings
from themis.embedding.base import Embedder
from themis.retrieval.fulltext import FullTextRetriever
from themis.retrieval.hybrid import HybridRetriever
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


def test_every_strategy_builds_and_names_itself() -> None:
    for name in STRATEGIES:
        assert build_retriever(name, Settings(), Loader()).name == name


def test_unknown_strategy() -> None:
    with pytest.raises(ValueError, match="unknown retrieval strategy"):
        build_retriever("bm25", Settings(), Loader())


def test_cli_offers_exactly_the_strategies() -> None:
    assert SEARCH_STRATEGIES == STRATEGIES
