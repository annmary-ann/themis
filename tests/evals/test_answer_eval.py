"""Answer eval scoring (#24), without a model or database."""

from collections import Counter

import pytest

from tests.fakes import OverlapNLI
from themis.evals import answers
from themis.evals.answer_eval import (
    Record,
    choose,
    coverage,
    report,
    score,
    summarize,
    unbacked_citations,
)
from themis.evals.answers import Gold, Question

GOLD_A = Gold(source_path="j1", ordinal=4, label="4", content_sha="a" * 12, citation="X")
GOLD_B = Gold(source_path="j1", ordinal=9, label="9", content_sha="b" * 12, citation="X")

ARREST = Question(
    id="h99", question="Can police arrest without a warrant?", audience="general",
    type="holding", expect="answer", reference="Yes, under section 41, if arrest is necessary.",
    key_points=["police arrest without warrant", "arrest must be strictly necessary"],
    gold=[GOLD_A, GOLD_B], years=(2022, 2022),
)  # fmt: skip
UK = Question(
    id="o99", question="What is the drink driving penalty in the UK?", audience="general",
    type="unanswerable", expect="decline", reference="Another country's law.",
    key_points=[], gold=[], years=None, decline_reason="out_of_scope",
)  # fmt: skip


def answered(**changes: object) -> Record:
    record = Record(
        id="h99", status="answered",
        text="Police may arrest without a warrant [S1]. Arrest must be necessary [S2].",
        draft="Police may arrest without a warrant [S1]. Bail is automatic [S3].",
        cited=["j1#4", "j7#2"], draft_cited=["j1#4", "j8#1"], sources=["j1#4", "j7#2", "j8#1"],
        citations_checked=4, citations_supported=3, sentences_removed=1,
        ms=1000, model_calls=4, input_tokens=900, output_tokens=100,
    )  # fmt: skip
    for name, value in changes.items():
        setattr(record, name, value)
    return record


def test_citations_are_scored_against_gold_paragraphs_and_judgments() -> None:
    row = score(ARREST, answered(), OverlapNLI())

    assert row["final_precision"] == 0.5  # j1#4 is gold, j7#2 isn't
    assert row["final_recall"] == 0.5  # one of two gold paragraphs cited
    assert row["final_judgment_precision"] == 0.5
    assert row["final_judgment_recall"] == 1.0  # the gold judgment j1 is cited
    assert row["retrieved_gold"] == 0.5
    assert row["groundedness"] == 0.75
    assert row["correct_behaviour"] is True


def test_the_draft_is_scored_as_if_it_had_shipped_unverified() -> None:
    row = score(ARREST, answered(), OverlapNLI())

    assert row["draft_precision"] == 0.5
    assert row["final_key_points"] == 1.0
    assert row["draft_key_points"] == 0.5  # the draft never says arrest must be necessary


def test_key_points_are_covered_only_when_the_answer_entails_them() -> None:
    nli = OverlapNLI()

    assert coverage(nli, "Arrest must be necessary [S1].", ["arrest must be necessary"]) == 1.0
    assert coverage(nli, "Bail is the rule.", ["arrest must be necessary"]) == 0.0
    assert coverage(nli, "", ["arrest must be necessary"]) == 0.0
    assert coverage(nli, "anything", []) is None


def test_a_wrong_decline_counts_against_recall_and_key_points() -> None:
    row = score(ARREST, answered(status="declined", text="", cited=[]), OverlapNLI())

    assert row["correct_behaviour"] is False
    assert row["final_recall"] == 0.0
    assert row["final_key_points"] == 0.0
    assert row["final_precision"] is None  # nothing cited, so precision is undefined


def test_declining_a_question_it_should_decline_is_correct() -> None:
    row = score(UK, Record(id="o99", status="declined", ms=500), OverlapNLI())

    assert row["correct_behaviour"] is True
    assert "final_precision" not in row


def test_summary_rates_and_latency_percentiles() -> None:
    nli = OverlapNLI()
    rows = [
        score(ARREST, answered(ms=1000), nli),
        score(ARREST, answered(ms=3000, status="declined", text="", cited=[]), nli),
        score(UK, Record(id="o99", status="declined", ms=2000), nli),
        score(UK, Record(id="o99", status="answered", ms=9000), nli),
    ]

    summary = summarize(rows)

    assert summary["answer_rate"] == 0.5
    assert summary["false_decline_rate"] == 0.5
    assert summary["correct_decline_rate"] == 0.5
    assert summary["p50_s"] == 3.0
    assert summary["p95_s"] == 9.0
    assert summary["final_recall"] == 0.25  # (0.5 + 0) / 2 answerable questions


def test_errors_are_counted_not_scored() -> None:
    row = score(ARREST, Record(id="h99", status="error", error="Timeout"), OverlapNLI())

    assert summarize([row])["errors"] == 1
    assert "final_recall" not in row


def test_the_report_has_the_draft_vs_final_table() -> None:
    nli = OverlapNLI()
    rows = [score(ARREST, answered(), nli), score(UK, Record("o99", "declined"), nli)]

    meta = {"run_id": "r1", "set_version": "1", "model": "m", "strategy": "s", "date": "d"}
    text = report(summarize(rows), {}, {}, meta)

    assert "| Key points covered | 50% | 100% |" in text
    assert "Out-of-scope / not-in-corpus questions declined | 100%" in text


def test_records_round_trip_through_json() -> None:
    record = answered()

    assert Record.from_json(record.to_json()) == record


def test_samples_are_stratified_by_type_and_reproducible() -> None:
    questions = answers.load()

    picked = choose(questions, 12, seed=1)
    types = Counter(q.type for q in questions if q.id in picked)

    assert len(picked) == 12
    assert set(types) == {q.type for q in questions}  # every type represented
    assert choose(questions, 12, seed=1) == picked
    assert len(choose(questions, None, seed=1)) == 100


@pytest.mark.parametrize("sample", [0, 200])
def test_no_sample_or_a_large_one_means_every_question(sample: int) -> None:
    assert len(choose(answers.load(), sample, seed=1)) == 100


def test_reporter_citations_no_given_paragraph_contains_are_counted() -> None:
    given = [
        {"anchor": "[SATHYANATH v. SAROJAMANI, 2022 INSC 529, para 28]",
         "text": "In Mohanlal Goenka (AIR 1953 SC 65), it was held so."},
        {"anchor": "[A v. B, para 2]", "text": ""},
    ]  # fmt: skip
    text = (
        "Sathyanath (2022 INSC 529) followed Mohanlal Goenka (AIR 1953 SC 65) [S1]. "
        "Paniben v. State of Gujarat, 1992 SCC 474, and Golak Nath, (1967) 1 SCC 1643 [S2]."
    )

    assert unbacked_citations(text, given) == 2
    assert unbacked_citations("No citation written out [S1].", given) == 0
