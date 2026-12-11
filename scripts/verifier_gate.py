"""The verifier quality gate (#25): replay saved drafts through the current verifier.

    uv run poe gate                          # what CI runs: replay, compare, exit 1 on a drop
    uv run poe gate build <run-id>           # freeze an answer-eval run's drafts as cases
    uv run poe gate run --record             # call the judge for cache misses (needs Ollama)
    uv run poe gate run --update-baseline    # accept the current numbers as the baseline

CI replays the judge from evals/gate/llm-cache and fails on a cache miss: a change to the
judge prompt or to what it is shown needs `run --record` locally, then commit the cache.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from themis.config import get_settings
from themis.evals import answer_eval, gate
from themis.llm.ollama import OllamaProvider
from themis.llm.wrappers import CacheMissError, Caching, Retrying
from themis.verify.verifier import build_verifier

RUNS = Path(".cache/evals/answers")
JUDGE_MODEL = "qwen2.5:3b"  # the judge the cache was recorded with


def build(run_id: str) -> int:
    records = [answer_eval.Record.from_json(line)
               for line in (RUNS / run_id / "records.jsonl").open(encoding="utf-8")]  # fmt: skip
    cases = [c for r in records if (c := gate.case_from(r))]
    gate.write_cases(cases)
    print(f"{len(cases)} cases from {run_id} written to {gate.CASES}", file=sys.stderr)
    return 0


def run(record: bool, update_baseline: bool) -> int:
    settings = get_settings()
    verifier = build_verifier(settings)
    core = OllamaProvider(JUDGE_MODEL, settings.ollama_url, settings.llm_timeout_s)
    judge = Caching(Retrying(core), gate.LLM_CACHE, "read-write" if record else "replay")
    try:
        records = [gate.replay(case, verifier, judge) for case in gate.load_cases()]
    except CacheMissError as exc:
        print(f"judge call not in {gate.LLM_CACHE}: {exc}\nThe verifier now asks the judge "
              "something new. Run `poe gate run --record` with Ollama running, then commit "
              "the cache.", file=sys.stderr)  # fmt: skip
        return 1
    current = gate.summary(gate.score(records, verifier.nli))
    if update_baseline or not gate.BASELINE.exists():
        gate.BASELINE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        print(f"baseline written to {gate.BASELINE}", file=sys.stderr)
    baseline = json.loads(gate.BASELINE.read_text(encoding="utf-8"))
    print(f"{len(records)} saved drafts replayed through the current verifier\n")
    print("| Metric | Baseline | Now |\n|---|---|---|")
    for name, then in baseline.items():
        now = current.get(name)
        counts = ("fabricated", "final_unbacked")
        show = str if name in counts else (lambda v: "-" if v is None else f"{v:.1%}")
        print(f"| {name} | {show(then)} | {show(now)} |")
    sys.stdout.flush()
    problems = gate.failures(current, baseline)
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    if problems:
        print("If the change is intended, run `poe gate run --update-baseline` and commit "
              "evals/gate/baseline.json with the reason.", file=sys.stderr)  # fmt: skip
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command")
    freeze = commands.add_parser("build", help="Freeze an answer-eval run's drafts as cases")
    freeze.add_argument("run_id")
    go = commands.add_parser("run", help="Replay the cases and compare with the baseline")
    go.add_argument("--record", action="store_true", help="Call the judge on cache misses")
    go.add_argument("--update-baseline", action="store_true")
    args = parser.parse_args()
    if args.command == "build":
        return build(args.run_id)
    if args.command == "run":
        return run(args.record, args.update_baseline)
    return run(record=False, update_baseline=False)


if __name__ == "__main__":
    sys.exit(main())
