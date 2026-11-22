import pytest
from sqlalchemy import Connection

from themis.retrieval.base import NO_FILTERS, Hit, SearchFilters
from themis.retrieval.hybrid import RRF_K, HybridRetriever, reciprocal_rank_fusion


def hits(*paragraph_ids: int) -> list[Hit]:
    return [Hit(pid, pid * 10, 99.0 - i) for i, pid in enumerate(paragraph_ids)]


def test_found_by_both_beats_top_of_one() -> None:
    fused = reciprocal_rank_fusion([("a", hits(1, 2, 3)), ("b", hits(4, 2, 5))])

    assert fused[0].paragraph_id == 2
    assert fused[0].score == pytest.approx(2 / (RRF_K + 2))
    assert fused[0].details == {"ranks": {"a": 2, "b": 2}}
    assert fused[0].judgment_id == 20


def test_scores_come_from_ranks_not_raw_scores() -> None:
    wild = [Hit(1, 1, 1e9), Hit(2, 2, -5.0)]
    tame = [Hit(2, 2, 0.9), Hit(1, 1, 0.8)]

    fused = reciprocal_rank_fusion([("a", wild), ("b", tame)])

    assert fused[0].score == fused[1].score
    assert [h.paragraph_id for h in fused] == [1, 2]  # tie: lower id first


def test_everything_from_every_list_is_kept_best_first() -> None:
    fused = reciprocal_rank_fusion([("a", hits(1, 2)), ("b", hits(3))])

    assert [h.paragraph_id for h in fused] == [1, 3, 2]
    assert fused[1].details == {"ranks": {"b": 1}}


def test_a_list_votes_once_per_paragraph() -> None:
    fused = reciprocal_rank_fusion([("a", hits(1, 1, 2))])

    assert fused[0].score == pytest.approx(1 / (RRF_K + 1))
    assert fused[1].details == {"ranks": {"a": 3}}


def test_empty_lists() -> None:
    assert reciprocal_rank_fusion([("a", []), ("b", [])]) == []


class Fixed:
    def __init__(self, name: str, result: list[Hit]) -> None:
        self.name = name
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


def test_hybrid_asks_each_strategy_for_depth_and_trims_to_limit() -> None:
    a, b = Fixed("a", hits(1, 2, 3)), Fixed("b", hits(3, 4))
    hybrid = HybridRetriever([a, b], depth=50)

    found = hybrid.search(None, "q", limit=2)  # type: ignore[arg-type]

    assert a.limits == b.limits == [50]
    assert [h.paragraph_id for h in found] == [3, 1]


def test_hybrid_depth_is_at_least_the_limit() -> None:
    a, b = Fixed("a", []), Fixed("b", [])

    HybridRetriever([a, b], depth=5).search(None, "q", limit=30)  # type: ignore[arg-type]

    assert a.limits == [30]


def test_hybrid_needs_two_strategies() -> None:
    with pytest.raises(ValueError, match="at least two"):
        HybridRetriever([Fixed("a", [])])
