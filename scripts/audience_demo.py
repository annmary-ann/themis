"""Ask one question for every audience and write the answers side by side (#37).

    python scripts/audience_demo.py "Can an undertrial get bail after years in jail?"

Uses the configured language model (THEMIS_LLM_PROVIDER) and search strategy against the
dev database, so it needs `poe up`, an ingested corpus and a model. Writes
reports/audiences-<date>.md with each answer as shown, what verification removed, and
the model usage, which is the evidence that the same question gets three differently
written answers that all pass the same citation check.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from typing import get_args

from themis.agent.graph import Agent
from themis.agent.search import DatabaseSearch
from themis.agent.state import Audience
from themis.config import get_settings
from themis.db import make_engine
from themis.llm.factory import build_llm
from themis.llm.wrappers import MemoryRecorder
from themis.retrieval.strategies import build_retriever
from themis.verify.verifier import build_verifier


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("question")
    args = parser.parse_args()

    settings = get_settings()
    engine = make_engine(settings)
    search = DatabaseSearch(engine, build_retriever(settings.search_strategy, settings))
    verifier = build_verifier(settings)
    lines = [f"# Audiences: {args.question}", "",
             f"Model: {settings.llm_provider} / {settings.llm_model}; search: "
             f"{settings.search_strategy}; {date.today().isoformat()}", ""]  # fmt: skip
    for audience in get_args(Audience):
        usage = MemoryRecorder()
        agent = Agent(
            build_llm(settings, usage),
            search,
            verifier,
            neighbours=search.neighbours,
            judgment_texts=search.judgment_texts,
        )
        started = time.perf_counter()
        result = agent.ask(args.question, audience)
        seconds = time.perf_counter() - started
        cited = [c for c in result.checks if c.cites]
        supported = sum(1 for c in cited if c.supported)
        tokens_in, tokens_out = usage.tokens
        lines += [
            f"## {audience}",
            "",
            f"{result.status}; {supported}/{len(cited)} citations supported; "
            f"{len(result.display.split())} words; {len(usage.calls)} model calls, "
            f"{tokens_in}+{tokens_out} tokens, {seconds:.0f} s"
            + (f"; {result.reason}" if result.reason else ""),
            "",
            result.display,
            "",
        ]
        print(f"{audience}: {result.status}, {seconds:.0f} s", file=sys.stderr)
    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    path = settings.reports_dir / f"audiences-{date.today().isoformat()}.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"written to {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
