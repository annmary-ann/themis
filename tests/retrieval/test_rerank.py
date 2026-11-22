from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from sqlalchemy import Connection

from tests.fakes import OverlapReranker
from themis.retrieval.base import NO_FILTERS, Hit, SearchFilters
from themis.retrieval.rerank import GROUP, RerankedRetriever


class Fixed:
    name = "base"

    def __init__(self, result: list[Hit]) -> None:
        self.result = result
        self.limits: list[int] = []

    def search(
        self,
        conn: Connection,  # noqa: ARG002
        query: str,  # noqa: ARG002
        filters: SearchFilters = NO_FILTERS,  # noqa: ARG002
        limit: int = 20,
    ) -> list[Hit]:
        self.limits.append(limit)
        return self.result[:limit]


class FakeConn:
    """Answers the reranker's one query: paragraph texts by id."""

    def __init__(self, texts: dict[int, str]) -> None:
        self.texts = texts

    def execute(self, statement: Any, params: dict[str, Any]) -> list[SimpleNamespace]:  # noqa: ARG002
        return [SimpleNamespace(id=i, text=self.texts[i]) for i in params["ids"]]


class Clock:
    """Advances ``step`` seconds every time it's read."""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


TEXTS = {
    1: "The appeal is dismissed.",
    2: "Police may arrest for a cognizable offence.",
    3: "Costs are awarded to the respondent.",
    4: "Arrest without warrant.",
}


def base_hits(*ids: int) -> list[Hit]:
    return [Hit(i, i * 10, 1.0 / rank, {"ranks": {"x": rank}}) for rank, i in enumerate(ids, 1)]


def run(retriever: RerankedRetriever, texts: dict[int, str], limit: int = 20) -> list[Hit]:
    conn: Any = FakeConn(texts)
    return retriever.search(conn, "arrest without warrant", limit=limit)


def test_reorders_by_reranker_score_and_keeps_base_details() -> None:
    retriever = RerankedRetriever(Fixed(base_hits(1, 2, 3, 4)), OverlapReranker())

    found = run(retriever, TEXTS)

    assert [h.paragraph_id for h in found] == [4, 2, 1, 3]  # 3 words, 1 word, then base order
    assert found[0].score == 3.0
    assert found[0].details == {"ranks": {"x": 4}, "base_rank": 4}
    assert found[0].judgment_id == 40
    assert retriever.name == "base-rerank"


def test_reads_depth_candidates_and_returns_limit() -> None:
    base = Fixed(base_hits(1, 2, 3, 4))
    retriever = RerankedRetriever(base, OverlapReranker(), depth=50)

    found = run(retriever, TEXTS, limit=2)

    assert base.limits == [50]
    assert [h.paragraph_id for h in found] == [4, 2]


def test_scores_in_base_order_a_group_at_a_time() -> None:
    texts = {i: f"text {i}" for i in range(1, 2 * GROUP + 2)}
    reranker = OverlapReranker()
    retriever = RerankedRetriever(Fixed(base_hits(*reversed(texts))), reranker)

    run(retriever, texts)

    assert [len(c) for c in reranker.calls] == [GROUP, GROUP, 1]
    assert reranker.calls[0] == [texts[i] for i in range(2 * GROUP + 1, GROUP + 1, -1)]


def test_does_not_start_a_group_that_would_end_past_the_budget() -> None:
    texts = {i: f"nothing {i}" if i <= GROUP else f"arrest {i}" for i in range(1, 3 * GROUP + 1)}
    reranker = OverlapReranker()
    # Each clock read advances 0.3 s. Start 0.3; group 1 runs 0.6-0.9 (300 ms). Before
    # group 2, 900 ms have passed: under the 1000 ms budget, but another 300 ms is not.
    retriever = RerankedRetriever(
        Fixed(base_hits(*texts)), reranker, budget_ms=1000, clock=Clock(0.3)
    )

    found = run(retriever, texts, limit=100)

    assert len(reranker.calls) == 1
    assert [h.paragraph_id for h in found] == list(texts)  # scored first, then base order
    assert [h.details.get("reranked", True) for h in found] == [True] * GROUP + [False] * (
        2 * GROUP
    )


def test_first_group_is_scored_even_if_the_base_search_used_the_budget() -> None:
    reranker = OverlapReranker()
    retriever = RerankedRetriever(Fixed(base_hits(1, 2)), reranker, budget_ms=1, clock=Clock(10.0))

    found = run(retriever, TEXTS)

    assert len(reranker.calls) == 1
    assert all("reranked" not in h.details for h in found)


def test_no_budget_scores_everything() -> None:
    texts = {i: f"text {i}" for i in range(1, 4 * GROUP + 1)}
    reranker = OverlapReranker()
    retriever = RerankedRetriever(Fixed(base_hits(*texts)), reranker, clock=Clock(100.0))

    run(retriever, texts, limit=100)

    assert sum(len(c) for c in reranker.calls) == 4 * GROUP


def test_ties_keep_base_order() -> None:
    texts = {1: "a", 2: "b", 3: "c"}
    retriever = RerankedRetriever(Fixed(base_hits(3, 1, 2)), OverlapReranker())

    assert [h.paragraph_id for h in run(retriever, texts)] == [3, 1, 2]


def test_no_candidates() -> None:
    reranker = OverlapReranker()
    retriever = RerankedRetriever(Fixed([]), reranker)

    assert run(retriever, {}) == []
    assert reranker.calls == []


@pytest.mark.parametrize("texts", [["one"], []])
def test_fake_reranker_scores_in_order(texts: Sequence[str]) -> None:
    assert OverlapReranker().score("one two", texts) == [1.0] * len(texts)
