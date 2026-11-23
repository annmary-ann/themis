"""Turn a grading sheet into evals/retrieval/judgments.jsonl (#16).

    python scripts/retrieval_judgments.py GRADES [--pool .cache/retrieval/pool.jsonl]

GRADES has one line per relevant paragraph: ``<query id> <candidate number> <grade>
<reason>``, numbering candidates in pool order within each query (as the pool viewer
prints them). Every other pooled paragraph is written as judged not relevant (grade 0).
Grades already in judgments.jsonl are kept as they are, including any a person has
reviewed, so a deeper or wider pool only adds the new candidates.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

OUT = Path("evals/retrieval/judgments.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grades", type=Path)
    parser.add_argument("--pool", type=Path, default=Path(".cache/retrieval/pool.jsonl"))
    args = parser.parse_args()

    sheet: dict[tuple[str, int], tuple[int, str]] = {}
    for line in args.grades.read_text(encoding="utf-8").splitlines():
        if line.strip():
            query_id, number, grade, reason = line.split(" ", 3)
            sheet[(query_id, int(number))] = (int(grade), reason)
    existing = {}
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                existing[(row["query_id"], row["source_path"], row["ordinal"])] = row
    counters: dict[str, int] = defaultdict(int)
    rows = []
    used = set()
    for line in args.pool.read_text(encoding="utf-8").splitlines():
        p = json.loads(line)
        counters[p["query_id"]] += 1
        key = (p["query_id"], counters[p["query_id"]])
        if (p["query_id"], p["source_path"], p["ordinal"]) in existing:
            continue  # already graded; kept below
        grade, reason = sheet.get(key, (0, ""))
        used.add(key)
        rows.append({
            "query_id": p["query_id"], "source_path": p["source_path"], "ordinal": p["ordinal"],
            "label": p["label"], "content_sha": p["content_sha"], "grade": grade,
            "reason": reason, "reviewed": False,
        })  # fmt: skip
    unknown = sorted(set(sheet) - used)
    if unknown:
        raise SystemExit(f"grades for candidates not in the pool: {unknown[:10]}")
    rows = list(existing.values()) + rows
    with OUT.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    relevant = sum(1 for r in rows if r["grade"] >= 1)
    print(f"{len(rows)} judgments ({relevant} relevant) -> {OUT}")


if __name__ == "__main__":
    main()
