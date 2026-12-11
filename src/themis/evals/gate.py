"""The quality gate CI runs on every pull request (#25): replay the verifier on saved drafts.

An answer eval needs the corpus database and a model, so it can't run on a CI runner. The
verifier is the part that decides what reaches the reader (ADR-0004), and it can be
replayed without either: an eval run saves each question's draft and the paragraphs the
draft was given (``Record.given``). The gate freezes those into ``evals/gate/cases.jsonl``,
runs the current verifier over them with the real NLI model, and replays the few judge
calls from a cache committed next to them. The replayed answers are scored exactly as
the answer eval scores them.

A change that makes the verifier keep unsupported citations raises groundedness and
lowers precision against gold; one that makes it throw away good answers lowers the
answer rate. Either fails the build. A deliberate change re-records the baseline.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from themis.agent.state import Passage
from themis.evals import answer_eval, answers
from themis.llm.base import LLMProvider
from themis.verify.verifier import Verifier, normalise_citations

DIRECTORY = Path("evals/gate")
CASES = DIRECTORY / "cases.jsonl"
BASELINE = DIRECTORY / "baseline.json"
LLM_CACHE = DIRECTORY / "llm-cache"
_CITE = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True)
class Limit:
    """How far a metric may move from the baseline before the gate fails."""

    metric: str
    below: float | None  # fail if lower than baseline - below
    above: float | None  # fail if higher than baseline + above


LIMITS = (
    # Answer metrics are means over the answerable questions (a decline scores 0).
    Limit("answer_rate", below=0.10, above=None),
    Limit("final_precision", below=0.05, above=None),
    Limit("final_judgment_precision", below=0.05, above=None),
    Limit("final_key_points", below=0.05, above=None),
    # A verifier that keeps more than it used to is as suspect as one that keeps less.
    Limit("groundedness", below=0.10, above=0.10),
)


def case_from(record: answer_eval.Record) -> dict[str, Any] | None:
    """What the gate keeps of a saved record: the draft and the paragraphs it was given.
    Text is kept only for paragraphs the draft cites; the verifier reads no others."""
    if not record.draft:
        return None
    cited = {int(n) for n in _CITE.findall(normalise_citations(record.draft))}
    given = [
        {**g, "text": g["text"] if n in cited else ""} for n, g in enumerate(record.given, start=1)
    ]
    return {"id": record.id, "draft": record.draft, "given": given}


def replay(case: dict[str, Any], verifier: Verifier, judge: LLMProvider) -> answer_eval.Record:
    """Verify a saved draft again and describe the outcome as the answer eval would."""
    given = case["given"]
    passages = [Passage(n, g["anchor"], g["text"]) for n, g in enumerate(given, start=1)]
    keys = {n: g["key"] for n, g in enumerate(given, start=1)}
    verified = verifier.verify(case["draft"], passages, judge)
    drafted = {int(n) for n in _CITE.findall(normalise_citations(case["draft"]))}
    kept = {int(n) for n in _CITE.findall(verified.text)}
    cited = [c for c in verified.checks if c.cites]
    return answer_eval.Record(
        id=case["id"],
        status="declined" if verified.empty else "answered",
        text="" if verified.empty else verified.text,
        draft=case["draft"],
        cited=sorted(keys[n] for n in kept if n in keys),
        draft_cited=sorted(keys[n] for n in drafted if n in keys),
        sources=[g["key"] for g in given],
        given=given,
        citations_checked=len(cited),
        citations_supported=sum(1 for c in cited if c.supported),
        # citations to sources the draft was never given that survived verification
        fabricated=sum(1 for n in kept if n not in keys),
        judge_calls=sum(1 for c in verified.checks if c.method == "judge"),
    )


def load_cases(path: Path = CASES) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_cases(cases: Iterable[dict[str, Any]], path: Path = CASES) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(c, ensure_ascii=False) for c in cases]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    keep = ("answer_rate", "fabricated", "final_unbacked", *(limit.metric for limit in LIMITS))
    full = answer_eval.summarize(rows)
    return {name: full[name] for name in dict.fromkeys(keep)}


def score(records: Sequence[answer_eval.Record], nli: Any) -> list[dict[str, Any]]:
    questions = {q.id: q for q in answers.load()}
    return [answer_eval.score(questions[r.id], r, nli) for r in records]


def failures(current: dict[str, Any], baseline: dict[str, Any]) -> list[str]:
    """Why the gate fails, empty when it passes."""
    problems = []
    if current.get("fabricated"):
        problems.append(f"{current['fabricated']} citation(s) to sources never given survived")
    if current.get("final_unbacked"):
        problems.append(f"{current['final_unbacked']} reporter citation(s) no source gives "
                        "survived")  # fmt: skip
    for limit in LIMITS:
        now, then = current.get(limit.metric), baseline.get(limit.metric)
        if now is None or then is None:
            continue
        if limit.below is not None and now < then - limit.below:
            problems.append(f"{limit.metric} fell to {now:.1%} from {then:.1%} "
                            f"(allowed: -{limit.below:.0%})")  # fmt: skip
        if limit.above is not None and now > then + limit.above:
            problems.append(f"{limit.metric} rose to {now:.1%} from {then:.1%} "
                            f"(allowed: +{limit.above:.0%})")  # fmt: skip
    return problems
