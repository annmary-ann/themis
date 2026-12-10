"""Run the agent over the answer set and score it (#24).

    uv run poe eval-answers run --sample 15          # a stratified subset (~45 min on CPU)
    uv run poe eval-answers run                      # all 100 questions (hours on CPU)
    uv run poe eval-answers run --run-id <id>        # resume an interrupted run
    uv run poe eval-answers report <id>              # re-score and rewrite the report

A run lives in .cache/evals/answers/<id>/: run.json (settings and the question list),
records.jsonl (one line per question, appended as each finishes, so a run resumes where
it stopped), scores.json and report.md. Uses the configured model and search strategy
against the dev database, with the same wiring as the API.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select

from themis.agent.state import Passage
from themis.api.app import build_services
from themis.config import get_settings
from themis.evals import answer_eval, answers
from themis.llm.wrappers import MemoryRecorder
from themis.storage.tables import judgments, paragraphs
from themis.verify.checks import Check
from themis.verify.verifier import normalise_citations

ROOT = Path(".cache/evals/answers")
_CITE = re.compile(r"\[S(\d+)\]")


def git_commit() -> str:
    head = Path(".git/HEAD")
    if not head.exists():
        return "unknown"
    ref = head.read_text().strip()
    if ref.startswith("ref: "):
        target = Path(".git") / ref[5:]
        return target.read_text().strip()[:12] if target.exists() else ref[5:]
    return ref[:12]


def removed_sentences(checks: list[Check]) -> int:
    """Sentences none of whose checks passed: the verifier removed them."""
    kept: dict[str, bool] = {}
    for check in checks:
        kept[check.sentence] = kept.get(check.sentence, False) or check.supported
    return sum(1 for ok in kept.values() if not ok)


def keys_for(engine: Any, ids: set[int]) -> dict[int, str]:
    if not ids:
        return {}
    query = (
        select(paragraphs.c.id, judgments.c.source_path, paragraphs.c.ordinal)
        .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
        .where(paragraphs.c.id.in_(sorted(ids)))
    )
    with engine.connect() as conn:
        return {r.id: answer_eval.key(r.source_path, r.ordinal) for r in conn.execute(query)}


def ask(services: Any, question: answers.Question) -> answer_eval.Record:
    usage = MemoryRecorder()
    started = time.perf_counter()
    sources: list[Passage] = []
    draft = ""
    first_draft = ""
    result = None
    try:
        agent = services.agent(usage)
        for _step, update in agent.steps(question.question, question.audience):
            sources = update.get("relevant", sources)
            draft = update.get("draft", draft)
            first_draft = update.get("first_draft", first_draft)
            result = update.get("result", result)
    except Exception as exc:  # record and carry on: one failure shouldn't end a long run
        return answer_eval.Record(question.id, "error", error=f"{type(exc).__name__}: {exc}",
                                  ms=(time.perf_counter() - started) * 1000)  # fmt: skip
    ms = (time.perf_counter() - started) * 1000
    if result is None:
        raise RuntimeError("the agent finished without a result")
    drafted = [int(n) for n in _CITE.findall(normalise_citations(draft))]
    draft_ids = {sources[n - 1].paragraph_id for n in drafted if 1 <= n <= len(sources)}
    final_ids = {c.paragraph_id for c in result.citations}
    source_ids = {p.paragraph_id for p in sources}
    keys = keys_for(services.engine, draft_ids | final_ids | source_ids)
    cited = [c for c in result.checks if c.cites]
    tokens_in, tokens_out = usage.tokens
    return answer_eval.Record(
        id=question.id,
        status=result.status,
        text=result.text if result.status == "answered" else "",
        draft=draft,
        first_draft=first_draft,
        recited=bool(first_draft),
        cited=sorted(keys[i] for i in final_ids),
        draft_cited=sorted(keys[i] for i in draft_ids),
        sources=[keys[p.paragraph_id] for p in sources],  # in S1, S2 ... order
        given=[
            {"label": f"S{n}", "key": keys[p.paragraph_id], "anchor": p.anchor, "text": p.text}
            for n, p in enumerate(sources, start=1)
        ],
        citations_checked=len(cited),
        citations_supported=sum(1 for c in cited if c.supported),
        sentences_removed=removed_sentences(result.checks),
        fabricated=sum(1 for c in cited if c.method == "existence"),
        judge_calls=sum(1 for c in result.checks if c.method == "judge"),
        queries=result.queries,
        reason=result.reason,
        ms=ms,
        model_calls=len(usage.calls),
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cost_usd=usage.cost_usd,
        checks=[asdict(c) for c in result.checks],
    )


def run(args: argparse.Namespace) -> str:
    settings = get_settings()
    questions = {q.id: q for q in answers.load()}
    run_id = args.run_id or datetime.now(UTC).strftime("%Y%m%d-%H%M") + f"-{settings.llm_model}"
    run_id = re.sub(r"[^A-Za-z0-9._-]", "-", run_id)
    folder = ROOT / run_id
    folder.mkdir(parents=True, exist_ok=True)
    meta_path = folder / "run.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        print(f"resuming {run_id}", file=sys.stderr)
    else:
        meta = {
            "run_id": run_id,
            "date": datetime.now(UTC).date().isoformat(),
            "set_version": answers.VERSION,
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "strategy": settings.search_strategy,
            "verify": {
                "model": settings.verify_model,
                "pass_at": settings.verify_pass_at,
                "fail_below": settings.verify_fail_below,
                "veto_model": settings.verify_veto_model,
            },
            "commit": git_commit(),
            "subset": f"stratified sample of {args.sample}, seed {args.seed}"
            if args.sample
            else (f"ids {args.ids}" if args.ids else ""),
            "ids": args.ids.split(",")
            if args.ids
            else answer_eval.choose(list(questions.values()), args.sample, args.seed),
        }
        meta_path.write_text(json.dumps(meta, indent=2))
    records_path = folder / "records.jsonl"
    done = set()
    if records_path.exists():
        done = {answer_eval.Record.from_json(line).id for line in records_path.open()}
    services = build_services(settings)
    todo = [i for i in meta["ids"] if i not in done]
    print(f"{len(done)} done, {len(todo)} to go", file=sys.stderr)
    for n, qid in enumerate(todo, start=1):
        record = ask(services, questions[qid])
        with records_path.open("a", encoding="utf-8") as out:
            out.write(record.to_json() + "\n")
        print(f"[{n}/{len(todo)}] {qid} {record.status} {record.ms / 1000:.0f}s "
              f"{record.error}", file=sys.stderr)  # fmt: skip
    return run_id


def report(run_id: str) -> None:
    from themis.verify.nli import OnnxNLI

    settings = get_settings()
    folder = ROOT / run_id
    meta = json.loads((folder / "run.json").read_text())
    questions = {q.id: q for q in answers.load()}
    records = [answer_eval.Record.from_json(line) for line in (folder / "records.jsonl").open()]
    nli = OnnxNLI(settings.verify_model, settings.data_dir / "models")
    rows = [answer_eval.score(questions[r.id], r, nli) for r in records]
    summary = answer_eval.summarize(rows)
    by_type = answer_eval.breakdown(rows, "type")
    by_audience = answer_eval.breakdown(rows, "audience")
    scores = {"meta": meta, "summary": summary, "by_type": by_type,
              "by_audience": by_audience, "rows": rows}  # fmt: skip
    (folder / "scores.json").write_text(json.dumps(scores, indent=2, default=str))
    text = answer_eval.report(summary, by_type, by_audience, meta)
    (folder / "report.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"written to {folder}", file=sys.stderr)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(dest="command", required=True)
    go = commands.add_parser("run", help="Ask the questions, then score them")
    go.add_argument("--sample", type=int, help="A stratified subset of this many questions")
    go.add_argument("--seed", type=int, default=24)
    go.add_argument("--ids", help="Comma-separated question ids instead of a sample")
    go.add_argument("--run-id", help="Resume this run, or name a new one")
    again = commands.add_parser("report", help="Score an existing run again")
    again.add_argument("run_id")
    args = parser.parse_args()
    if args.command == "run":
        report(run(args))
    else:
        report(args.run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
