"""Scoring the agent's answers against the answer set (#24).

One ``Record`` per question holds what the agent did: its status, the draft and the final
answer, which paragraphs each cited, what verification decided, and time and tokens.
``score`` turns a record into metrics; ``summarize`` aggregates them; ``report`` writes
markdown. Everything here is pure, so it's unit-tested without a model or database; the
runner (``scripts/answer_eval.py``) produces the records.

Metrics (see docs/results.md for how to read them):

- **Abstention.** Answerable questions answered (vs wrongly declined); decline questions
  declined.
- **Citations vs gold.** Precision and recall of cited paragraphs against the gold
  paragraphs, and the same at judgment level. Gold isn't exhaustive, so precision here is
  a lower bound: a correct citation outside gold counts against it.
- **Groundedness.** The share of the draft's citations the verifier found supported, and
  the share of drafted sentences it removed. The final answer is grounded by
  construction, so this measures the model, not the gate.
- **Answer quality.** Key-point coverage: the share of the question's key points the
  answer entails, scored by the same local NLI model the verifier uses. It is a proxy:
  an answer can cover a point in words the model doesn't recognise.
- **With vs without the verifier.** Citation and key-point metrics on the raw draft (as
  if shipped unverified) and on the final answer.
- **Cost.** Latency p50/p95, model calls, tokens and cost per question.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from themis.evals.answers import Question
from themis.verify.cases import reports
from themis.verify.nli import NLIModel, best_entailment

KEY_POINT_AT = 0.5  # entailment at or above which a key point counts as covered
_MARKER = re.compile(r"\s*\[S\d+\]")


@dataclass
class Record:
    id: str
    status: str  # answered / declined / error
    text: str = ""  # final answer, [S1] markers
    draft: str = ""  # the model's draft before verification
    first_draft: str = ""  # set when the draft was re-asked for citations (#72)
    recited: bool = False
    cited: list[str] = field(default_factory=list)  # paragraph keys "path#ordinal", final
    draft_cited: list[str] = field(default_factory=list)  # keys cited in the draft
    sources: list[str] = field(default_factory=list)  # keys the draft was given, S1 first
    # What the draft saw, in order with text, so the verifier can be replayed without a
    # model or database (#25)
    given: list[dict[str, Any]] = field(default_factory=list)
    citations_checked: int = 0
    citations_supported: int = 0
    sentences_removed: int = 0
    fabricated: int = 0  # citations to sources the draft wasn't given
    judge_calls: int = 0
    queries: list[str] = field(default_factory=list)
    reason: str = ""
    ms: float = 0.0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""
    checks: list[dict[str, Any]] = field(default_factory=list)  # every verification decision

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, line: str) -> Record:
        return cls(**json.loads(line))


def key(source_path: str, ordinal: int) -> str:
    return f"{source_path}#{ordinal}"


def _judgment(paragraph_key: str) -> str:
    return paragraph_key.rsplit("#", 1)[0]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _plain(text: str) -> str:
    return _MARKER.sub("", text).strip()


def coverage(nli: NLIModel, answer: str, points: Sequence[str]) -> float | None:
    """Share of key points the answer entails (best window of the answer)."""
    if not points or not answer.strip():
        return 0.0 if points else None
    plain = _plain(answer)
    covered = sum(1 for p in points if best_entailment(nli, plain, p).entailment >= KEY_POINT_AT)
    return covered / len(points)


def _citation_metrics(cited: Sequence[str], gold: set[str]) -> dict[str, float | None]:
    cited_set = set(cited)
    judgments = {_judgment(k) for k in cited_set}
    gold_judgments = {_judgment(k) for k in gold}
    return {
        "precision": _ratio(len(cited_set & gold), len(cited_set)),
        "recall": _ratio(len(cited_set & gold), len(gold)),
        "judgment_precision": _ratio(
            sum(1 for k in cited_set if _judgment(k) in gold_judgments), len(cited_set)
        ),
        "judgment_recall": _ratio(len(judgments & gold_judgments), len(gold_judgments)),
    }


def score(question: Question, record: Record, nli: NLIModel) -> dict[str, Any]:
    """Metrics for one question. Answer metrics are None where they don't apply."""
    answered = record.status == "answered"
    row: dict[str, Any] = {
        "id": question.id,
        "type": question.type,
        "audience": question.audience,
        "expect": question.expect,
        "status": record.status,
        "correct_behaviour": answered if question.expect == "answer" else not answered,
        "ms": record.ms,
        "model_calls": record.model_calls,
        "recited": record.recited,
        "tokens": record.input_tokens + record.output_tokens,
        "cost_usd": record.cost_usd,
    }
    if question.expect != "answer" or record.status == "error":
        return row
    gold = {key(g.source_path, g.ordinal) for g in question.gold}
    row["retrieved_gold"] = _ratio(len(set(record.sources) & gold), len(gold))
    row["groundedness"] = _ratio(record.citations_supported, record.citations_checked)
    row["sentences_removed"] = record.sentences_removed
    row["fabricated"] = record.fabricated
    row["judge_calls"] = record.judge_calls
    for stage, cited, text in (
        ("draft", record.draft_cited, record.draft),
        ("final", record.cited if answered else [], record.text if answered else ""),
    ):
        for name, value in _citation_metrics(cited, gold).items():
            row[f"{stage}_{name}"] = value
        row[f"{stage}_key_points"] = coverage(nli, text, question.key_points)
        row[f"{stage}_unbacked"] = unbacked_citations(text, record.given)
    return row


def unbacked_citations(text: str, given: Sequence[dict[str, Any]]) -> int:
    """Reporter citations ("(1992) 1 SCC 474", "2022 INSC 105") the text writes out that
    none of the paragraphs the draft was given contains, title included (#98)."""
    known = reports("\n".join(f"{g.get('anchor', '')}\n{g.get('text', '')}" for g in given))
    return sum(1 for key in reports(text) if key not in known)


# ---------- aggregation ----------


def _mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else None


def _percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


ANSWER_METRICS = (
    "final_precision", "final_recall", "final_judgment_precision", "final_judgment_recall",
    "final_key_points", "draft_precision", "draft_recall", "draft_judgment_precision",
    "draft_judgment_recall", "draft_key_points", "groundedness", "retrieved_gold",
)  # fmt: skip


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["expect"] == "answer"]
    to_decline = [r for r in rows if r["expect"] == "decline"]
    answered = [r for r in answerable if r["status"] == "answered"]
    ms = [r["ms"] for r in rows if r["status"] != "error"]
    summary: dict[str, Any] = {
        "questions": len(rows),
        "errors": sum(1 for r in rows if r["status"] == "error"),
        "answer_rate": _ratio(len(answered), len(answerable)),
        "false_decline_rate": _ratio(
            sum(1 for r in answerable if r["status"] == "declined"), len(answerable)
        ),
        "correct_decline_rate": _ratio(
            sum(1 for r in to_decline if r["status"] == "declined"), len(to_decline)
        ),
        "p50_s": (_percentile(ms, 0.5) or 0) / 1000 if ms else None,
        "p95_s": (_percentile(ms, 0.95) or 0) / 1000 if ms else None,
        "model_calls": _mean(r["model_calls"] for r in rows),
        "tokens": _mean(r["tokens"] for r in rows),
        "cost_usd": _mean(r["cost_usd"] for r in rows),
        "sentences_removed": _mean(r.get("sentences_removed") for r in answerable),
        "fabricated": sum(r.get("fabricated") or 0 for r in answerable),
        "draft_unbacked": sum(r.get("draft_unbacked") or 0 for r in answerable),
        "final_unbacked": sum(r.get("final_unbacked") or 0 for r in answerable),
        "recited": sum(1 for r in rows if r.get("recited")),
    }
    # Answer metrics over every answerable question (a wrong decline scores 0 on the final
    # answer), so a gate that declines everything can't look precise.
    for name in ANSWER_METRICS:
        summary[name] = _mean(r.get(name) for r in answerable)
    return summary


def breakdown(rows: Sequence[dict[str, Any]], field_: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r[field_], []).append(r)
    return {name: summarize(group) for name, group in sorted(groups.items())}


# ---------- report ----------


def _fmt(value: Any, percent: bool = False) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.0%}" if percent else f"{value:.2f}"
    return str(value)


def report(
    summary: dict[str, Any],
    by_type: dict[str, dict[str, Any]],
    by_audience: dict[str, dict[str, Any]],
    meta: dict[str, Any],
    note: Callable[[], str] | None = None,
) -> str:
    s = summary

    def pct(value: Any) -> str:
        return _fmt(value, percent=True)

    lines = [
        f"# Answer eval: {meta.get('run_id', '')}",
        "",
        f"{s['questions']} questions (answer set v{meta.get('set_version')}"
        f"{', ' + meta['subset'] if meta.get('subset') else ''}); model "
        f"{meta.get('model')}; search {meta.get('strategy')}; {meta.get('date')}.",
        "",
        "| Behaviour | |",
        "|---|---|",
        f"| Answerable questions answered | {pct(s['answer_rate'])} |",
        f"| Answerable questions wrongly declined | {pct(s['false_decline_rate'])} |",
        f"| Out-of-scope / not-in-corpus questions declined | {pct(s['correct_decline_rate'])} |",
        f"| Errors | {s['errors']} |",
        "",
        "| Answer quality (answerable questions) | Draft (no verifier) | Final (verified) |",
        "|---|---|---|",
        f"| Key points covered | {pct(s['draft_key_points'])} | {pct(s['final_key_points'])} |",
        f"| Citation precision vs gold (lower bound) | {pct(s['draft_precision'])} "
        f"| {pct(s['final_precision'])} |",
        f"| Citation precision, same judgment as gold | {pct(s['draft_judgment_precision'])} "
        f"| {pct(s['final_judgment_precision'])} |",
        f"| Citation recall vs gold | {pct(s['draft_recall'])} | {pct(s['final_recall'])} |",
        f"| Gold judgments cited | {pct(s['draft_judgment_recall'])} "
        f"| {pct(s['final_judgment_recall'])} |",
        f"| Reporter citations written out that no source gives | {s['draft_unbacked']} "
        f"| {s['final_unbacked']} |",
        "",
        "| Grounding and cost | |",
        "|---|---|",
        f"| Draft citations the verifier found supported | {pct(s['groundedness'])} |",
        f"| Drafted sentences removed per answer | {_fmt(s['sentences_removed'])} |",
        f"| Citations to sources never given (fabricated) | {s['fabricated']} |",
        f"| Drafts re-asked for citations | {s['recited']} |",
        f"| Gold paragraphs among the sources the draft saw | {pct(s['retrieved_gold'])} |",
        f"| Latency p50 / p95 | {_fmt(s['p50_s'])} s / {_fmt(s['p95_s'])} s |",
        f"| Model calls / tokens per question | {_fmt(s['model_calls'])} / {_fmt(s['tokens'])} |",
        f"| Cost per question | ${_fmt(s['cost_usd'])} |",
        "",
    ]
    for title, groups in (("type", by_type), ("audience", by_audience)):
        lines += [
            f"| By {title} | n | Answered | Key points | Precision vs gold | Grounded |",
            "|---|---|---|---|---|---|",
        ]
        for name, g in groups.items():
            answered = pct(g["answer_rate"]) if g["answer_rate"] is not None else (
                f"declined {pct(g['correct_decline_rate'])}")  # fmt: skip
            lines.append(
                f"| {name} | {g['questions']} | {answered} | {pct(g['final_key_points'])} "
                f"| {pct(g['final_precision'])} | {pct(g['groundedness'])} |"
            )
        lines.append("")
    if note:
        lines += [note(), ""]
    return "\n".join(lines)


def choose(questions: Sequence[Question], sample: int | None, seed: int) -> list[str]:
    """Every question, or ``sample`` of them spread across question types."""
    if not sample or sample >= len(questions):
        return [q.id for q in questions]
    rng = random.Random(seed)  # noqa: S311 - reproducible sampling, not security
    by_type: dict[str, list[str]] = {}
    for q in questions:
        by_type.setdefault(q.type, []).append(q.id)
    for ids in by_type.values():
        rng.shuffle(ids)
    chosen: list[str] = []
    while len(chosen) < sample:
        for ids in by_type.values():
            if ids and len(chosen) < sample:
                chosen.append(ids.pop())
    return sorted(chosen)
