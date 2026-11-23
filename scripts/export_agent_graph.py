"""Write the agent graph, as LangGraph builds it, into docs/architecture.md (#18).

    python scripts/export_agent_graph.py            # needs langgraph (poe test-docker env)

The diagram sits between the agent-graph markers; a test fails if it drifts from the code.
"""

from __future__ import annotations

from pathlib import Path

from themis.agent.graph import Agent
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import MemoryRecorder, Recording

DOC = Path("docs/architecture.md")
START, END = "<!-- agent-graph:start -->", "<!-- agent-graph:end -->"


def diagram() -> str:
    agent = Agent(Recording(FakeProvider(), MemoryRecorder()), lambda _q, _f, _n: [])
    return f"{START}\n```mermaid\n{agent.mermaid().strip()}\n```\n{END}"


def main() -> None:
    text = DOC.read_text(encoding="utf-8")
    before, _, rest = text.partition(START)
    _, _, after = rest.partition(END)
    DOC.write_text(before + diagram() + after, encoding="utf-8", newline="\n")
    print(f"agent graph written to {DOC}")


if __name__ == "__main__":
    main()
