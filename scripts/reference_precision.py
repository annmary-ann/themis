"""Precision of reference extraction, from the hand-reviewed sample in evals/references.

    uv run python scripts/reference_precision.py [evals/references/review-2022.jsonl]

Each row is one extracted reference with a verdict:

- ``correct``: the provision and its statute (or the citation) are right
- ``wrong_statute``: a real provision attached to the wrong statute
- ``not_a_provision``: the text wasn't a statute provision at all
- ``unresolved``: no statute attached (not scored for statute precision)

"dev" is the sample the rules were tuned on; "heldout" was drawn afterwards and
reviewed before any further change, so it is the honest number. Verdicts describe the
extractor as it was at review time; see docs/data.md for what changed since.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ORDER = ("named", "defined", "inherited", "default", "inferred")
EXPLICIT = ("named", "defined", "inherited")


def pct(good: int, total: int) -> str:
    return f"{good}/{total} = {good / total:.1%}" if total else "-"


def main(path: Path) -> None:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    for split in ("dev", "heldout"):
        part = [r for r in rows if r["split"] == split]
        provisions = [r for r in part if r["type"] == "provision"]
        attached = [r for r in provisions if r["verdict"] in ("correct", "wrong_statute")]
        by_resolution: dict[str, Counter[str]] = defaultdict(Counter)
        for r in attached:
            by_resolution[r["resolution"]][r["verdict"]] += 1
        citations = [r for r in part if r["type"] == "citation"]
        detected = [r for r in provisions if r["verdict"] != "not_a_provision"]

        print(
            f"\n## {split}: {len({r['sample'] for r in part})} paragraphs, {len(part)} references\n"
        )
        print("| Statute found by | Correct |")
        print("|---|---|")
        for name in ORDER:
            counts = by_resolution.get(name, Counter())
            print(f"| {name} | {pct(counts['correct'], sum(counts.values()))} |")
        explicit = [r for r in attached if r["resolution"] in EXPLICIT]
        good = sum(r["verdict"] == "correct" for r in explicit)
        print(f"| **explicit (named + defined + inherited)** | **{pct(good, len(explicit))}** |")
        good = sum(r["verdict"] == "correct" for r in attached)
        print(f"| **all with a statute** | **{pct(good, len(attached))}** |")
        print(f"\nProvisions that really are provisions: {pct(len(detected), len(provisions))}")
        unresolved = sum(r["verdict"] == "unresolved" for r in provisions)
        print(f"Provisions left unresolved: {unresolved}/{len(provisions)}")
        good = sum(r["verdict"] == "correct" for r in citations)
        print(f"Case citations correct: {pct(good, len(citations))}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "evals/references/review-2022.jsonl"))
