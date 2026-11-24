"""Serve the demo page without a language model, to check how it looks and works (#22).

    python scripts/preview_page.py          # http://localhost:8000

Search, the database and the real citation verifier are used;
only the language model is replaced by a stand-in that "drafts" by quoting the first
sentence of each of the top paragraphs. The answers are therefore extracts, not
answers: use this to check the page, never to record the README demo.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence

import uvicorn

from themis.agent.graph import Agent, AgentConfig
from themis.agent.search import DatabaseSearch
from themis.api.app import build_services, create_app
from themis.config import get_settings
from themis.llm.base import Message, Params
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import Recorder, Recording
from themis.logs import configure_logging
from themis.retrieval.strategies import build_retriever
from themis.verify.verifier import build_verifier

_SOURCE = re.compile(r"\[S(\d+)\] [^\n]*\n([^\n]+)")


def extractive(messages: Sequence[Message], _params: Params) -> str:
    system, user = messages[0].content, messages[-1].content
    if "in scope" in system:
        return json.dumps({"category": "indian_law", "reason": "preview", "year_from": None,
                           "year_to": None})  # fmt: skip
    if "search queries" in system:
        return json.dumps({"queries": [user]})
    if "For each source" in system:
        return json.dumps({"relevant": [f"S{n}" for n, _ in _SOURCE.findall(user)][:4]})
    if "support the sentence" in system:
        return json.dumps({"supported": False, "reason": "preview: no judge"})
    sentences = []
    for number, text in _SOURCE.findall(user)[:3]:
        body = re.sub(r"^\(?\d+[.)]\s*", "", text.strip())  # the paragraph's own number
        first = re.split(r"(?<=[.!?])\s+(?=[A-Z])", body)[0][:400]
        sentences.append(f"{first.rstrip('.')} [S{number}].")
    return " ".join(sentences)


def main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_format)
    from themis import tracing

    tracing.configure("themis-preview")
    services = build_services(settings)
    search = DatabaseSearch(services.engine, build_retriever(settings.search_strategy, settings))
    verifier = build_verifier(settings)

    def agent(recorder: Recorder) -> Agent:
        llm = Recording(FakeProvider(extractive, name="preview"), recorder)
        return Agent(llm, search, verifier, AgentConfig(max_attempts=1))

    services.agent = agent
    print("PREVIEW: drafts are quoted extracts, not model answers", file=sys.stderr)
    uvicorn.run(create_app(services), host="0.0.0.0", port=8000, log_config=None)  # noqa: S104
    return 0


if __name__ == "__main__":
    sys.exit(main())
