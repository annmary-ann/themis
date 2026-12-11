"""The verifier quality gate (#25), without a model: the logic, and the committed cases."""

from tests.fakes import OverlapNLI
from themis.evals import answers, gate
from themis.evals.answer_eval import Record
from themis.llm.fake import FakeProvider
from themis.verify.verifier import Verifier

ARREST = "Police may arrest without a warrant for a cognizable offence when necessary."
GIVEN = [
    {"label": "S1", "key": "j1#4", "anchor": "[A v. B, para 4]", "text": ARREST},
    {"label": "S2", "key": "j1#9", "anchor": "[A v. B, para 9]", "text": "Unrelated costs."},
]
DRAFT = (
    "Police may arrest without a warrant for a cognizable offence [S1]. "
    "The court awarded ten lakh rupees [S2]. Bail is always refused [S7]."
)
BASELINE = {
    "answer_rate": 0.5,
    "fabricated": 0,
    "final_precision": 0.5,
    "final_judgment_precision": 0.8,
    "final_key_points": 0.2,
    "groundedness": 0.4,
}


def verifier() -> Verifier:
    return Verifier(OverlapNLI(), pass_at=0.7, fail_below=0.2)


def test_a_case_keeps_text_only_for_cited_paragraphs() -> None:
    record = Record(id="h99", status="answered", draft="Arrest needs reasons [S1].", given=GIVEN)

    case = gate.case_from(record)

    assert case is not None
    assert [g["text"] for g in case["given"]] == [ARREST, ""]
    assert gate.case_from(Record(id="o05", status="declined")) is None


def test_replay_keeps_the_supported_citation_and_drops_the_rest() -> None:
    case = {"id": "h99", "draft": DRAFT, "given": GIVEN}

    record = gate.replay(case, verifier(), FakeProvider())

    assert record.status == "answered"
    assert record.cited == ["j1#4"]
    assert record.draft_cited == ["j1#4", "j1#9"]  # S7 was never given: no key
    assert record.fabricated == 0
    assert (record.citations_checked, record.citations_supported) == (3, 1)


def test_unchanged_numbers_pass() -> None:
    assert gate.failures(dict(BASELINE), BASELINE) == []


def test_a_verifier_that_keeps_too_much_fails() -> None:
    now = {**BASELINE, "groundedness": 0.9, "final_precision": 0.3}

    problems = gate.failures(now, BASELINE)

    assert any("groundedness rose" in p for p in problems)
    assert any("final_precision fell" in p for p in problems)


def test_a_verifier_that_keeps_too_little_fails() -> None:
    problems = gate.failures({**BASELINE, "answer_rate": 0.1}, BASELINE)

    assert problems == ["answer_rate fell to 10.0% from 50.0% (allowed: -10%)"]


def test_a_surviving_fabricated_citation_always_fails() -> None:
    assert gate.failures({**BASELINE, "fabricated": 1}, BASELINE)


def test_small_moves_within_the_limits_pass() -> None:
    now = {**BASELINE, "groundedness": 0.45, "final_precision": 0.47}

    assert gate.failures(now, BASELINE) == []


def test_the_committed_cases_are_scorable() -> None:
    ids = {q.id for q in answers.load()}
    cases = gate.load_cases()

    assert len(cases) >= 15
    for case in cases:
        assert case["id"] in ids
        assert case["draft"]
        assert all({"label", "key", "anchor", "text"} <= set(g) for g in case["given"])


def test_a_surviving_reporter_citation_no_source_gives_always_fails() -> None:
    assert gate.failures({**BASELINE, "final_unbacked": 1}, BASELINE)
