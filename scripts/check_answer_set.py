"""Check the answer eval set (#23) against the database: every gold paragraph must exist
with the same text it was labelled on.

    uv run poe check-answers                                   # Docker, dev database
    uv run poe check-answers --review .cache/answers/review.md # plus a review sheet

Prints the set's make-up and exits 1 listing any stale gold paragraphs (for example after
a re-split), which must be relabelled before answer scores mean anything.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from sqlalchemy import select

from themis.db import make_engine
from themis.evals import answers
from themis.evals.retrieval import find_paragraphs
from themis.storage.tables import paragraphs


def write_review(questions: list[answers.Question], path: Path) -> None:
    """A sheet for checking each question against its gold paragraphs, in full."""
    lines = [
        f"# Answer set v{answers.VERSION}: review sheet",
        "",
        "For each question: is the reference answer right and fully supported by the gold",
        "paragraphs? Fix `reference`, `key_points` or `gold` in evals/answers.jsonl and set",
        "`reviewed: true`.",
        "",
    ]
    with make_engine().connect() as conn:
        ids = find_paragraphs(conn, [g.key for q in questions for g in q.gold])
        query = select(paragraphs.c.id, paragraphs.c.text).where(
            paragraphs.c.id.in_(list(ids.values()))
        )
        texts: dict[int, str] = {row.id: row.text for row in conn.execute(query)}
    for q in questions:
        done = " - reviewed" if q.reviewed else ""
        lines += [f"## {q.id} ({q.type}, {q.audience}){done}", "", f"**Q:** {q.question}", ""]
        lines += [f"**Reference:** {q.reference}", ""]
        lines += [f"- {point}" for point in q.key_points]
        for g in q.gold:
            body = " ".join(texts.get(ids.get(g.key, -1), "(missing)").split())
            lines += ["", f"> **{g.citation}, para {g.label}** ({g.source_path}#{g.ordinal})"]
            lines += [f"> {body}"]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"review sheet written to {path}")


def main() -> int:
    questions = answers.load()
    if "--review" in sys.argv:
        write_review(questions, Path(sys.argv[sys.argv.index("--review") + 1]))
    print(f"answer set v{answers.VERSION}: {len(questions)} questions")
    print(json.dumps(answers.summary(questions), indent=2))
    with make_engine().connect() as conn:
        stale = answers.stale_gold(conn, questions)
    golds = sum(len(q.gold) for q in questions)
    if stale:
        print(f"{len(stale)} of {golds} gold paragraphs are stale:", file=sys.stderr)
        for qid, gold in stale:
            print(f"  {qid}: {gold.source_path}#{gold.ordinal} para {gold.label}", file=sys.stderr)
        return 1
    print(f"all {golds} gold paragraphs match the database")
    return 0


if __name__ == "__main__":
    sys.exit(main())
