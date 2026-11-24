"""Compare NLI models on the verifier's probe set (#68).

    uv run poe nli-compare                       # every candidate in CANDIDATES
    uv run poe nli-compare Xenova/nli-deberta-v3-xsmall

evals/nli/probes.jsonl holds (premise, claim, supported) pairs: claims stated inside a
negation, a rejected submission, an argument the court refused, or a decision reversed
on appeal, each with its true counterpart, plus the paraphrases and fakes from #59.
Each claim is scored the way the verifier scores it: its best window against the
premise, attribution stripped. A claim passes at the verifier's pass_at (0.7), fails
below fail_below (0.2), and anything between would go to the LLM judge. "With guard"
adds the frame check (themis.verify.frames) the verifier applies after an NLI pass.

The decisive number is **false passes**: a wrong claim kept. A false fail only loses a
sentence; a false pass shows the reader something the source doesn't say.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from themis.config import get_settings
from themis.verify.frames import framed_problem
from themis.verify.nli import OnnxNLI, best_window
from themis.verify.verifier import unattributed

CANDIDATES = (
    "Xenova/nli-deberta-v3-xsmall",
    "Xenova/nli-deberta-v3-small",
    "Xenova/nli-deberta-v3-base",
    "Xenova/DeBERTa-v3-base-mnli-fever-anli",
)
PROBES = Path("evals/nli/probes.jsonl")


def main() -> int:
    settings = get_settings()
    probes = [json.loads(line) for line in PROBES.read_text(encoding="utf-8").splitlines()]
    models = sys.argv[1:] or list(CANDIDATES)
    pass_at, fail_below = settings.verify_pass_at, settings.verify_fail_below
    n_false = sum(not p["supported"] for p in probes)
    n_true = len(probes) - n_false
    lines = [
        f"{len(probes)} probes ({n_true} true, {n_false} false); pass >= {pass_at}, "
        f"fail < {fail_below}, judge in between",
        "",
        "| Model | Size | False passes | ... with guard | True kept | ... with guard | "
        "To judge (false / true) | ms per probe |",
        "|---|---|---|---|---|---|---|---|",
    ]
    notes: list[str] = []
    cache = settings.data_dir / "models"
    for model in models:
        nli = OnnxNLI(model, cache)
        stem = model.split("/")[-1].lower()
        size = sum(f.stat().st_size for f in cache.rglob("*.onnx") if stem in str(f).lower())
        nli.score([("warm up", "warm up")])
        raw_pass, guard_pass, true_kept, guard_kept, judge_f, judge_t = [], [], [], [], 0, 0
        lost: list[str] = []
        started = time.perf_counter()
        for p in probes:
            claim = unattributed(p["claim"])
            entailment, window = best_window(nli, p["premise"], claim)
            score = entailment.entailment
            passed = score >= pass_at
            guarded = passed and framed_problem(claim, window) is None
            if fail_below <= score < pass_at:
                judge_f += not p["supported"]
                judge_t += p["supported"]
            if p["supported"]:
                true_kept += [p["id"]] if passed else []
                guard_kept += [p["id"]] if guarded else []
                if passed and not guarded:
                    lost.append(p["id"])
            else:
                raw_pass += [f"{p['id']} ({score:.2f})"] if passed else []
                guard_pass += [f"{p['id']} ({score:.2f})"] if guarded else []
        ms = (time.perf_counter() - started) * 1000 / len(probes)
        lines.append(
            f"| {model} | {size / 1e6:.0f} MB | {len(raw_pass)}/{n_false} | "
            f"**{len(guard_pass)}/{n_false}** | {len(true_kept)}/{n_true} | "
            f"{len(guard_kept)}/{n_true} | {judge_f} / {judge_t} | {ms:.0f} |"
        )
        notes.append(
            f"- {model}: false passes {', '.join(raw_pass) or 'none'}; with guard "
            f"{', '.join(guard_pass) or 'none'}; true claims the guard removes: "
            f"{', '.join(lost) or 'none'}"
        )
        print(f"{model}: done", file=sys.stderr)
    print("\n".join([*lines, "", *notes]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
