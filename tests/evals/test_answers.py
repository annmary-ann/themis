"""The answer eval set (#23) is well formed and has the mix the issue asks for."""

import json
from pathlib import Path

import pytest

from themis.evals import answers

QUESTIONS = answers.load()


def test_one_hundred_questions_fifteen_to_decline() -> None:
    assert len(QUESTIONS) == 100
    declined = [q for q in QUESTIONS if q.expect == "decline"]
    assert len(declined) == 15
    reasons = answers.summary(QUESTIONS)["decline_reason"]
    assert reasons == {"out_of_scope": 5, "not_in_corpus": 10}


def test_the_mix_covers_holdings_statutes_and_comparisons() -> None:
    types = answers.summary(QUESTIONS)["type"]

    assert types["holding"] >= 20
    assert types["statute"] >= 15
    assert types["comparison"] >= 10
    assert set(answers.summary(QUESTIONS)["audience"]) == {"general", "student", "practitioner"}


def test_every_answerable_question_has_gold_and_a_reference() -> None:
    for q in QUESTIONS:
        if q.expect == "answer":
            assert q.gold, q.id
            assert len(q.reference.split()) >= 15, q.id
            assert q.years == (2022, 2022), q.id


def test_reused_questions_match_the_retrieval_set() -> None:
    retrieval = {
        row["id"]: row["query"]
        for row in map(json.loads, Path("evals/retrieval/queries.jsonl").read_text().splitlines())
    }
    reused = [q for q in QUESTIONS if q.retrieval_id]

    assert len(reused) == 50
    for q in reused:
        assert retrieval[q.retrieval_id] == q.question, q.id


def test_new_questions_draw_on_judgments_outside_the_retrieval_set() -> None:
    retrieval_paths = {
        json.loads(row)["source_path"]
        for row in Path("evals/retrieval/judgments.jsonl").read_text().splitlines()
    }
    new = [q for q in QUESTIONS if q.expect == "answer" and not q.retrieval_id]

    assert len(new) == 35
    assert all(g.source_path not in retrieval_paths for q in new for g in q.gold)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"gold": []}, "needs gold"),
        ({"decline_reason": "out_of_scope"}, "can't have a decline reason"),
        ({"expect": "decline"}, "needs type and decline_reason"),
        ({"id": "question-1"}, "pattern"),
        ({"audience": "judge"}, "audience"),
    ],
)
def test_malformed_rows_are_rejected_with_their_line(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    row = json.loads(Path("evals/answers.jsonl").read_text().splitlines()[0]) | change
    path = tmp_path / "answers.jsonl"
    path.write_text(json.dumps(row) + "\n")

    with pytest.raises(ValueError, match=message) as error:
        answers.load(path)
    assert ":1:" in str(error.value)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = Path("evals/answers.jsonl").read_text().splitlines()[0]
    path = tmp_path / "answers.jsonl"
    path.write_text(f"{line}\n{line}\n")

    with pytest.raises(ValueError, match="duplicate"):
        answers.load(path)
