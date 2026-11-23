import json
import math
from pathlib import Path

import pytest

from themis.evals.retrieval import (
    Judgment,
    ParagraphKey,
    Query,
    grades_by_query,
    judged_at,
    load_judgments,
    load_queries,
    ndcg_at,
    paired_bootstrap,
    recall_at,
    reciprocal_rank,
    score_query,
    summarize,
)


def k(n: int) -> ParagraphKey:
    return ParagraphKey("2022_1_1_10", n)


GOLD = {k(1): 2, k(2): 1, k(3): 0, k(4): 2}  # 3 relevant, one judged non-relevant


def test_recall_counts_only_relevant_grades() -> None:
    ranked = [k(3), k(1), k(9), k(2), k(8), k(4)]

    assert recall_at(ranked, GOLD, 5) == pytest.approx(2 / 3)
    assert recall_at(ranked, GOLD, 20) == 1.0
    assert recall_at(ranked, {k(3): 0}, 5) == 0.0  # no relevant paragraphs at all


def test_reciprocal_rank_is_first_relevant_hit() -> None:
    assert reciprocal_rank([k(3), k(9), k(2)], GOLD) == pytest.approx(1 / 3)
    assert reciprocal_rank([k(3), k(9)], GOLD) == 0.0


def test_ndcg_is_one_for_the_ideal_order_and_uses_grades() -> None:
    ideal = [k(1), k(4), k(2)]
    swapped = [k(2), k(1), k(4)]

    assert ndcg_at(ideal, GOLD, 10) == pytest.approx(1.0)
    expected = (1 + 3 / math.log2(3) + 3 / 2) / (3 + 3 / math.log2(3) + 1 / 2)
    assert ndcg_at(swapped, GOLD, 10) == pytest.approx(expected)
    assert ndcg_at([k(9)], {k(9): 0}, 10) == 0.0


def test_judged_share_shows_how_much_rests_on_the_pool() -> None:
    assert judged_at([k(1), k(9), k(3), k(8)], GOLD, 20) == 0.5
    assert judged_at([], GOLD, 20) == 1.0


def test_summary_averages_queries_and_reports_latency() -> None:
    query = Query("q1", "text", "general", "topic")
    scores = [
        score_query(query, [k(1), k(4), k(2)], GOLD, 0.010),
        score_query(query, [k(9)], GOLD, 0.030),
    ]

    summary = summarize("fulltext", scores)

    assert summary.recall_20 == pytest.approx(0.5)
    assert summary.mrr == pytest.approx(0.5)
    assert summary.p50_ms == pytest.approx(10)
    assert summary.p95_ms == pytest.approx(30)


def test_conflicting_grades_are_rejected() -> None:
    judgments = [Judgment("q1", k(1), "abc", 2), Judgment("q1", k(1), "abc", 0)]

    with pytest.raises(ValueError, match="conflicting"):
        grades_by_query(judgments)


def test_files_round_trip(tmp_path: Path) -> None:
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        json.dumps({"id": "k01", "query": "q", "audience": "student", "kind": "known-item",
                    "seed": {"source_path": "2022_1_1_10", "ordinal": 4}}) + "\n\n",
        encoding="utf-8",
    )  # fmt: skip
    judgments = tmp_path / "judgments.jsonl"
    judgments.write_text(
        json.dumps({"query_id": "k01", "source_path": "2022_1_1_10", "ordinal": 4,
                    "content_sha": "abc", "grade": 2}) + "\n",
        encoding="utf-8",
    )  # fmt: skip

    (query,) = load_queries(queries)
    (judgment,) = load_judgments(judgments)

    assert query.seed == k(4)
    assert (query.year_from, query.year_to) == (2022, 2022)
    assert (judgment.key, judgment.grade, judgment.reviewed) == (k(4), 2, False)


def test_paired_bootstrap_brackets_the_mean_difference() -> None:
    a = [0.9, 0.8, 0.7, 0.9, 0.6, 0.8]
    b = [0.5, 0.6, 0.4, 0.7, 0.5, 0.6]

    mean, low, high = paired_bootstrap(a, b, samples=2000)

    assert mean == pytest.approx(0.2333, abs=1e-3)
    assert 0 < low <= mean <= high
    assert paired_bootstrap([0.5, 0.5], [0.5, 0.5]) == (0.0, 0.0, 0.0)
