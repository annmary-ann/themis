"""Record real answers for the demo page's examples (#31).

    python scripts/record_examples.py                  # every question below
    python scripts/record_examples.py --keep 1,2,4,6   # then keep the ones worth showing

On a free CPU Space a live answer takes minutes, so the page offers a few saved answers
that open at once. Each is recorded here through the real app: the same ``/ask`` stream a
visitor gets, from the configured model, search and verifier. Nothing is edited. The page
labels them as saved, with the date and model. Writes src/themis/api/static/examples.json;
the full recording (every question, kept or not) goes to reports/examples-<date>.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from themis.api.app import create_default
from themis.config import get_settings

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "src" / "themis" / "api" / "static" / "examples.json"

# (question, audience). Questions a visitor might ask, across areas of law, mostly from the
# answer set (evals/answers.jsonl) where the model's answers held up in earlier runs, and
# one request Themis should refuse, to show a decline. The first recording (9 Dec) of
# other questions gave too many declines and fragments; see #97, #98, #99.
QUESTIONS: list[tuple[str, str]] = [
    ("Can an unmarried woman have an abortion?", "general"),  # t03
    (
        "Does a woman have a right to live in the shared household under the Domestic "
        "Violence Act even if she owns no part of it?",
        "general",
    ),  # s01
    ("Can a Permanent Lok Adalat decide a dispute on its merits?", "student"),  # h03
    ("When can a court quash an FIR under Section 482 CrPC?", "practitioner"),
    ("Can a woman claim maintenance after divorce under Section 125 CrPC?", "general"),
    (
        "To convict for poppy straw under the NDPS Act, must the prosecution prove the "
        "plant was papaver somniferum L?",
        "practitioner",
    ),  # h07
    (
        "Can an electricity regulator revise a tariff it already fixed for a past period "
        "during a truing-up exercise?",
        "practitioner",
    ),  # h11
    ("Can you find me a good divorce lawyer in Kochi?", "general"),
]


def events(lines: Any) -> Any:
    """Parse a server-sent event stream into (event, data) pairs."""
    name, data = "message", ""
    for line in lines:
        if line.startswith("event: "):
            name = line[7:]
        elif line.startswith("data: "):
            data += line[6:]
        elif line == "":
            if data:
                yield name, json.loads(data)
            name, data = "message", ""


def record(client: TestClient, question: str, audience: str) -> dict[str, Any]:
    started = time.monotonic()
    steps: list[dict[str, Any]] = []
    final: dict[str, Any] | None = None
    with client.stream("POST", "/ask", json={"question": question, "audience": audience}) as r:
        r.raise_for_status()
        for name, data in events(r.iter_lines()):
            if name == "status":
                steps.append({"step": data["step"], "message": data["message"]})
            elif name == "error":
                raise RuntimeError(data["detail"])
            elif name == "final":
                final = data
    if final is None:
        raise RuntimeError("the stream ended without a final event")
    return {
        "question": question,
        "audience": audience,
        "seconds": round(time.monotonic() - started),
        "steps": steps,
        "final": final,
    }


def summary(example: dict[str, Any]) -> str:
    final = example["final"]
    cited = [c for c in final["checks"] if c.get("label") is not None]
    held = sum(1 for c in cited if c.get("supported"))
    return (
        f"{final['status']:8} {held}/{len(cited)} citations verified, "
        f"{example['seconds']} s: {example['question']}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--keep",
        help="Comma-separated 1-based numbers from the last "
        "recording to put on the page, in this order (no model calls)",
    )
    args = parser.parse_args()

    today = date.today().isoformat()
    report = ROOT / "reports" / f"examples-{today}.json"

    if args.keep:
        recording = json.loads(report.read_text(encoding="utf-8"))
        picked = [recording["examples"][int(n) - 1] for n in args.keep.split(",")]
        page = {k: v for k, v in recording.items() if k != "examples"} | {"examples": picked}
        OUT.write_text(json.dumps(page, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        for example in picked:
            print(summary(example))
        print(f"wrote {OUT.relative_to(ROOT)}")
        return 0

    settings = get_settings()
    recording: dict[str, Any] = {
        "recorded": today,
        "model": settings.llm_model,
        "search": settings.search_strategy,
        "examples": [],
    }
    with TestClient(create_default()) as client:
        for n, (question, audience) in enumerate(QUESTIONS, 1):
            example = record(client, question, audience)
            recording["examples"].append(example)
            print(f"[{n}] {summary(example)}", flush=True)

    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(recording, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {report.relative_to(ROOT)}; pick with --keep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
