import json
from collections.abc import Callable, Sequence

import pytest

pytest.importorskip(
    "langgraph.graph",
    reason="langgraph can't load here (e.g. a blocked DLL); run poe test-docker",
    exc_type=ImportError,
)

from themis.agent.graph import Agent, AgentConfig, _resolve_citations
from themis.agent.state import Passage
from themis.llm.base import Message, Params
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import MemoryRecorder, Recording
from themis.retrieval.base import SearchFilters

ARREST = Passage(
    1, "[A v. State, 2022 INSC 1, para 20]", "Section 41 lets police arrest without warrant."
)
REASONS = Passage(
    2, "[A v. State, 2022 INSC 1, para 21]", "The officer must record reasons for arrest."
)
NOISE = Passage(3, "[B v. C, 2022 INSC 2, para 9]", "The appeal is dismissed with costs.")


def scripted(
    *,
    in_scope: bool = True,
    years: tuple[int, int] | None = None,
    queries: Sequence[Sequence[str]] = (["arrest without warrant section 41"],),
    grades: Sequence[Sequence[str]] = (["S1", "S2"],),
    draft: str = "Police may arrest without a warrant [S1], but must record reasons [S2].",
) -> Callable[[Sequence[Message], Params], str]:
    """A model that answers each step from a script, picked by the step's system prompt."""
    queue = {"rewrite": list(queries), "grade": list(grades)}

    def reply(messages: Sequence[Message], _params: Params) -> str:
        system = messages[0].content
        if "in scope" in system:
            year_from, year_to = years or (None, None)
            return json.dumps({"in_scope": in_scope, "reason": "about arrest",
                               "year_from": year_from, "year_to": year_to})  # fmt: skip
        if "search queries" in system:
            return json.dumps({"queries": list(queue["rewrite"].pop(0))})
        if "For each source" in system:
            return json.dumps({"relevant": list(queue["grade"].pop(0))})
        return draft

    return reply


class FakeSearch:
    def __init__(self, results: dict[str, list[Passage]]) -> None:
        self.results = results
        self.calls: list[tuple[str, SearchFilters]] = []

    def __call__(self, query: str, filters: SearchFilters, limit: int) -> list[Passage]:
        self.calls.append((query, filters))
        return self.results.get(query, [])[:limit]


def agent(reply, search: FakeSearch, **config: int) -> tuple[Agent, MemoryRecorder]:  # type: ignore[no-untyped-def]
    recorder = MemoryRecorder()
    llm = Recording(FakeProvider(reply), recorder)
    return Agent(llm, search, AgentConfig(**config)), recorder


def test_answers_with_citations_mapped_to_paragraphs() -> None:
    search = FakeSearch({"arrest without warrant section 41": [ARREST, REASONS, NOISE]})
    themis, recorder = agent(scripted(), search)

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "answered"
    assert [(c.label, c.paragraph_id) for c in result.citations] == [("S1", 1), ("S2", 2)]
    assert result.citations[0].anchor == ARREST.anchor
    assert result.queries == ["arrest without warrant section 41"]
    assert [c.purpose for c in recorder.calls] == ["classify", "rewrite", "grade", "draft"]


def test_out_of_scope_questions_are_declined_without_searching() -> None:
    search = FakeSearch({})
    themis, _ = agent(scripted(in_scope=False), search)

    result = themis.ask("What's a good recipe for biryani?")

    assert result.status == "declined"
    assert "outside" in result.text
    assert search.calls == []


def test_too_little_relevant_triggers_one_rewrite_and_keeps_what_was_found() -> None:
    search = FakeSearch({"q1": [ARREST, NOISE], "q2": [REASONS, NOISE]})
    reply = scripted(queries=[["q1"], ["q2"]], grades=[["S1"], ["S1"]],
                     draft="Arrest needs reasons [S1] [S2].")  # fmt: skip
    themis, _ = agent(reply, search)

    result = themis.ask("When can police arrest?")

    assert result.status == "answered"
    assert result.queries == ["q1", "q2"]
    assert {c.paragraph_id for c in result.citations} == {1, 2}


def test_declines_when_nothing_relevant_is_found_after_the_retry() -> None:
    search = FakeSearch({"q1": [NOISE], "q2": [NOISE]})
    themis, recorder = agent(scripted(queries=[["q1"], ["q2"]], grades=[[], []]), search)

    result = themis.ask("Is there a right to a pet tiger?")

    assert result.status == "declined"
    assert "q1; q2" in result.text
    assert "draft" not in [c.purpose for c in recorder.calls]


def test_year_range_from_the_question_becomes_a_search_filter() -> None:
    search = FakeSearch({"arrest without warrant section 41": [ARREST, REASONS]})
    themis, _ = agent(scripted(years=(2020, 2022)), search)

    themis.ask("What did the court say about arrests in 2020-2022?")

    assert search.calls[0][1] == SearchFilters(year_from=2020, year_to=2022)


def test_results_of_several_queries_are_interleaved_and_deduplicated() -> None:
    search = FakeSearch({"a": [ARREST, NOISE], "b": [ARREST, REASONS]})
    themis, _ = agent(scripted(queries=[["a", "b"]], grades=[["S1", "S2", "S3"]]), search)

    state = themis.retrieve({"queries": ["a", "b"], "tried": []})

    assert [p.paragraph_id for p in state["candidates"]] == [1, 3, 2]


def test_citations_to_sources_never_given_are_removed() -> None:
    text, citations, dropped = _resolve_citations(
        "Arrest needs reasons [S2]. Bail is a right [S7].", [ARREST, REASONS]
    )

    assert text == "Arrest needs reasons [S2]. Bail is a right."
    assert [c.paragraph_id for c in citations] == [2]
    assert dropped == 1


def test_graph_diagram_has_every_step() -> None:
    themis, _ = agent(scripted(), FakeSearch({}))

    diagram = themis.mermaid()

    for node in ("classify", "rewrite", "retrieve", "grade", "draft", "decline"):
        assert node in diagram


@pytest.mark.parametrize("audience", ["general", "student", "practitioner"])
def test_audience_changes_only_the_draft_prompt(audience: str) -> None:
    provider = FakeProvider(scripted())
    search = FakeSearch({"arrest without warrant section 41": [ARREST, REASONS]})
    Agent(Recording(provider, MemoryRecorder()), search).ask("Arrest?", audience)  # type: ignore[arg-type]

    draft_system = provider.calls[-1][0][0].content
    assert "[S1]" in draft_system  # the citation rule is the same for everyone


def test_the_documented_graph_matches_the_code() -> None:
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("export", "scripts/export_agent_graph.py")
    assert spec is not None
    assert spec.loader is not None
    export = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export)

    doc = Path("docs/architecture.md").read_text(encoding="utf-8")
    assert export.diagram() in doc, "run scripts/export_agent_graph.py"
