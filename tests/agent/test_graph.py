import json
from collections.abc import Callable, Sequence

import pytest

pytest.importorskip(
    "langgraph.graph",
    reason="langgraph can't load here (e.g. a blocked DLL); run poe test-docker",
    exc_type=ImportError,
)

from tests.fakes import OverlapNLI
from themis.agent.graph import Agent, AgentConfig, _resolve_citations, uncited_blocks
from themis.agent.state import Passage
from themis.llm.base import Message, Params
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import MemoryRecorder, Recording
from themis.retrieval.base import SearchFilters
from themis.verify.verifier import Verifier

ARREST = Passage(
    1, "[A v. State, 2022 INSC 1, para 20]", "Section 41 lets police arrest without warrant."
)
REASONS = Passage(
    2, "[A v. State, 2022 INSC 1, para 21]", "The officer must record reasons for arrest."
)
NOISE = Passage(3, "[B v. C, 2022 INSC 2, para 9]", "The appeal is dismissed with costs.")
GOOD_DRAFT = (
    "Section 41 lets police arrest without a warrant [S1]. "
    "The officer must record reasons for the arrest [S2]."
)


def scripted(
    *,
    in_scope: bool = True,
    years: tuple[int, int] | None = None,
    queries: Sequence[Sequence[str]] = (["arrest without warrant cognisable offence"],),
    grades: Sequence[Sequence[str]] = (["S1", "S2"],),
    draft: str = GOOD_DRAFT,
    judge: bool = False,
    recite: str | None = None,
) -> Callable[[Sequence[Message], Params], str]:
    """A model that answers each step from a script, picked by the step's system prompt."""
    queue = {"rewrite": list(queries), "grade": list(grades)}

    def reply(messages: Sequence[Message], _params: Params) -> str:
        system = messages[0].content
        if "missing citations" in system:
            assert recite is not None, "the draft was re-asked unexpectedly"
            return recite
        if "support the sentence" in system:
            return json.dumps({"supported": judge, "reason": "scripted"})
        if "in scope" in system:
            year_from, year_to = years or (None, None)
            category = "indian_law" if in_scope else "other_country"
            return json.dumps({"category": category, "reason": "about arrest",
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
    return Agent(llm, search, Verifier(OverlapNLI()), AgentConfig(**config)), recorder


def test_answers_with_citations_mapped_to_paragraphs() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS, NOISE]})
    themis, recorder = agent(scripted(), search)

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "answered"
    assert [(c.label, c.paragraph_id) for c in result.citations] == [("S1", 1), ("S2", 2)]
    assert result.citations[0].anchor == ARREST.anchor
    assert result.queries == ["arrest without warrant cognisable offence"]
    assert [c.purpose for c in recorder.calls] == ["classify", "rewrite", "grade", "draft"]
    assert [(c.label, c.method, c.supported) for c in result.checks] == [
        ("S1", "nli", True),
        ("S2", "nli", True),
    ]
    assert result.text == GOOD_DRAFT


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
                     draft=GOOD_DRAFT)  # fmt: skip
    themis, _ = agent(reply, search)

    result = themis.ask("When can police arrest?")

    assert result.status == "answered"
    assert result.queries == ["q1", "q2"]
    assert {c.paragraph_id for c in result.citations} == {1, 2}


def test_a_section_number_the_question_does_not_give_never_reaches_the_search() -> None:
    search = FakeSearch({"bail for drunk driving IPC": [ARREST, REASONS]})
    reply = scripted(queries=[["bail for drunk driving Section 305 IPC"]], draft=GOOD_DRAFT)
    themis, _ = agent(reply, search)

    result = themis.ask("Can a drunk and drive case get a bail?")

    assert result.queries == ["bail for drunk driving IPC"]


def test_declines_when_nothing_relevant_is_found_after_the_retry() -> None:
    search = FakeSearch({"q1": [NOISE], "q2": [NOISE]})
    themis, recorder = agent(scripted(queries=[["q1"], ["q2"]], grades=[[], []]), search)

    result = themis.ask("Is there a right to a pet tiger?")

    assert result.status == "declined"
    assert result.text.startswith("Themis couldn't find a judgment that answers this")
    assert "q1" not in result.text  # the searches are in queries, not the text (#84)
    assert result.queries == ["q1", "q2"]
    assert "draft" not in [c.purpose for c in recorder.calls]


def test_year_range_from_the_question_becomes_a_search_filter() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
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


def test_planted_fake_citations_never_reach_the_answer() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    draft = (
        f"{GOOD_DRAFT} Bail is a right in every case [S7]. "
        "The court awarded ten lakh rupees as compensation [S1]. Arrests are always illegal."
    )
    themis, _ = agent(scripted(draft=draft), search)

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "answered"
    assert result.text == GOOD_DRAFT
    assert [c.paragraph_id for c in result.citations] == [1, 2]
    assert {c.method for c in result.checks if not c.supported} == {"existence", "nli"}
    # "Arrests are always illegal." had no citation: it borrowed [S1] and still failed
    assert any(c.inherited and not c.supported for c in result.checks)
    assert result.reason == "removed 3 unsupported sentence(s); removed 2 unsupported citation(s)"


def test_declines_when_verification_leaves_nothing() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    draft = "The court awarded ten lakh rupees [S1]. Bail is a right [S9]."
    themis, recorder = agent(scripted(draft=draft), search)

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "declined"
    assert result.citations == []
    assert "won't answer" in result.text
    assert "draft was supported" in result.reason
    assert len(result.checks) == 2  # kept for evals even though nothing is shown
    assert recorder.calls[-1].purpose == "draft"


def test_uncertain_sentences_are_judged_by_the_model_and_recorded_as_verify() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    draft = "Police may arrest for any offence whatsoever without a warrant [S1]."
    themis, recorder = agent(scripted(draft=draft, judge=False), search)

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "declined"
    assert [c.purpose for c in recorder.calls][-1] == "verify"
    assert result.checks[0].method == "judge"


def test_graph_diagram_has_every_step() -> None:
    themis, _ = agent(scripted(), FakeSearch({}))

    diagram = themis.mermaid()

    for node in ("classify", "rewrite", "retrieve", "grade", "draft", "verify", "decline"):
        assert node in diagram


@pytest.mark.parametrize("audience", ["general", "student", "practitioner"])
def test_audience_changes_only_the_draft_prompt(audience: str) -> None:
    provider = FakeProvider(scripted())
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    Agent(Recording(provider, MemoryRecorder()), search, Verifier(OverlapNLI())).ask(
        "Arrest?",
        audience,  # type: ignore[arg-type]
    )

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


@pytest.mark.parametrize(
    ("category", "in_scope"),
    [("indian_law", True), ("other_country", False), ("not_legal", False), ("services", False)],
)
def test_only_indian_law_questions_are_in_scope(category: str, in_scope: bool) -> None:
    from themis.agent.prompts import Classification

    reply = Classification(reason="r", category=category)

    assert reply.in_scope is in_scope


def test_the_scope_prompt_leans_towards_answering_when_unsure() -> None:
    from themis.agent import prompts

    system = prompts.classify("Can a Permanent Lok Adalat decide a dispute?")[0].content

    assert "If unsure, choose indian_law" in system
    assert "particular case, statute or organisation" in system


def test_the_citation_rule_shows_the_format_without_a_sentence_to_copy() -> None:
    from themis.agent import prompts

    # A small model copied an example sentence into its answers (#67).
    assert "<first point> [S1]. <second point> [S2]." in prompts.CITATION_RULES
    assert "appeal" not in prompts.CITATION_RULES


UNCITED_DRAFT = (
    "Section 41 lets the police arrest a person without a warrant in the cases it lists, "
    "and the officer must record the reasons for doing so."
)


def test_a_draft_with_an_uncited_paragraph_is_asked_again_once() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    themis, recorder = agent(scripted(draft=UNCITED_DRAFT, recite=GOOD_DRAFT), search)

    states = [update for _, update in themis.steps("Can the police arrest without a warrant?")]
    result = states[-1]["result"]

    assert result.status == "answered"
    assert result.text == GOOD_DRAFT
    assert [c.purpose for c in recorder.calls] == [
        "classify",
        "rewrite",
        "grade",
        "draft",
        "recite",
    ]
    assert any(s.get("first_draft") == UNCITED_DRAFT for s in states)


def test_the_first_draft_is_kept_when_asking_again_does_not_help() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    themis, recorder = agent(
        scripted(draft=UNCITED_DRAFT, recite=UNCITED_DRAFT + " Again."), search
    )

    result = themis.ask("Can the police arrest without a warrant?")

    assert result.status == "declined"  # still uncited: the verifier keeps nothing
    assert [c.purpose for c in recorder.calls].count("recite") == 1  # asked once, not again


def test_a_well_cited_draft_is_not_asked_again() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    themis, recorder = agent(scripted(), search)  # recite=None: asking again would fail

    themis.ask("Can the police arrest without a warrant?")

    assert "recite" not in [c.purpose for c in recorder.calls]


def test_uncited_blocks_ignores_headings_and_counts_any_citation_form() -> None:
    long_uncited = "The court said a great many things about arrest in this long paragraph here."
    text = "\n".join([
        "Key points:",  # short: a heading, not a claim
        long_uncited,
        "The officer must record the reasons for an arrest in writing [S2, para 21].",
        "The officer must record the reasons for an arrest in writing every time [S9].",
    ])  # fmt: skip

    assert uncited_blocks(text, sources=2) == [
        long_uncited,
        "The officer must record the reasons for an arrest in writing every time [S9].",
    ]


def test_a_draft_citing_source_headings_is_labelled_without_asking_again() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS]})
    draft = (
        "Section 41 lets police arrest without a warrant [A v. State, 2022 INSC 1, para 20]. "
        "The officer must record reasons for the arrest [A v. State, 2022 INSC 1, para 21]."
    )
    themis, recorder = agent(scripted(draft=draft), search)  # recite=None: must not re-ask

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "answered"
    assert result.text == GOOD_DRAFT
    assert "recite" not in [c.purpose for c in recorder.calls]


def test_declines_when_the_little_that_survives_does_not_answer_the_question() -> None:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS, NOISE]})
    draft = (
        "The court awarded ten lakh rupees as compensation [S1]. "
        "Every undertrial must be released at once [S2]. "
        "Bail can never be refused to anyone [S1]. "
        "The appeal is dismissed with costs [S3]."
    )
    reply = scripted(grades=[["S1", "S2", "S3"]], draft=draft)
    themis, _ = agent(reply, search)

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "declined"
    assert "doesn't answer your question" in result.text
    assert result.reason == "what the sources support doesn't answer the question"
    assert any(c.supported for c in result.checks)  # one sentence was true, just beside the point


def test_declines_when_only_a_lower_courts_ruling_survives() -> None:
    # t03 on the Space (#101): the High Court's view, reversed in the same judgment
    ruling = Passage(
        7, "[X v. Principal Secretary, 2022 INSC 740, para 5]",
        "The High Court held that an unmarried woman whose pregnancy arose out of a "
        "consensual relationship is not covered by Rule 3B.",
    )  # fmt: skip
    search = FakeSearch({"arrest without warrant cognisable offence": [ruling, REASONS]})
    draft = (
        "No, an unmarried woman cannot have an abortion in India [S2]. "
        "The High Court held that an unmarried woman whose pregnancy arose out of a "
        "consensual relationship is not covered by Rule 3B [S1]."
    )
    themis, _ = agent(scripted(grades=[["S1", "S2"]], draft=draft), search)

    result = themis.ask("Can an unmarried woman have an abortion?")

    assert result.status == "declined"
    assert "not what the Supreme Court decided" in result.text
    assert result.reason == "only a lower court's ruling or a party's argument was supported"
    assert any(c.supported for c in result.checks)  # the ruling was true, just not the law


BEFORE = Passage(4, "[A v. State, 2022 INSC 1, para 19]", "Arrest is a serious matter for liberty.")
AFTER = Passage(5, "[A v. State, 2022 INSC 1, para 22]", "Reasons must be recorded in writing.")


class FakeNeighbours:
    def __init__(self, around: dict[int, list[Passage]]) -> None:
        self.around = around
        self.calls: list[list[int]] = []

    def __call__(self, ids: Sequence[int]) -> dict[int, list[Passage]]:
        self.calls.append(list(ids))
        return {i: self.around[i] for i in ids if i in self.around}


def neighbour_agent(grades, around, **config: int):  # type: ignore[no-untyped-def]
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS, NOISE]})
    recorder = MemoryRecorder()
    llm = Recording(FakeProvider(scripted(grades=grades)), recorder)
    neighbours = FakeNeighbours(around)
    themis = Agent(llm, search, Verifier(OverlapNLI()), AgentConfig(**config), neighbours)
    return themis, recorder, neighbours


def test_relevant_neighbours_of_the_best_hits_are_graded_and_placed_after_them() -> None:
    around = {1: [BEFORE, REASONS], 2: [ARREST, AFTER]}  # REASONS/ARREST were already candidates
    themis, recorder, neighbours = neighbour_agent([["S1", "S2"], ["S1", "S2"]], around)

    state = themis.grade({"question": "q", "candidates": [ARREST, REASONS, NOISE]})

    assert neighbours.calls == [[1, 2]]
    assert [p.paragraph_id for p in state["relevant"]] == [1, 4, 2, 5]
    grade_calls = [c for c in recorder.calls if c.purpose == "grade"]
    assert len(grade_calls) == 2  # candidates, then only the new neighbours


def test_neighbours_the_grader_rejects_are_not_added() -> None:
    themis, _, _ = neighbour_agent([["S1"], []], {1: [BEFORE]})

    state = themis.grade({"question": "q", "candidates": [ARREST, REASONS, NOISE]})

    assert [p.paragraph_id for p in state["relevant"]] == [1]


def test_neighbours_never_push_the_draft_past_its_source_budget() -> None:
    themis, _, _ = neighbour_agent([["S1", "S2"], ["S1", "S2"]],
                                   {1: [BEFORE], 2: [AFTER]}, max_sources=3)  # fmt: skip

    state = themis.grade({"question": "q", "candidates": [ARREST, REASONS, NOISE]})

    assert [p.paragraph_id for p in state["relevant"]] == [1, 4, 2]  # 1 free slot, 1 neighbour


def test_neighbours_never_push_a_graded_hit_out() -> None:
    # neighbours-v1: placing neighbours first and cutting at the budget dropped gold hits
    around = {1: [BEFORE], 2: [AFTER]}
    themis, recorder, neighbours = neighbour_agent([["S1", "S2"]], around, max_sources=2)

    state = themis.grade({"question": "q", "candidates": [ARREST, REASONS, NOISE]})

    assert [p.paragraph_id for p in state["relevant"]] == [1, 2]
    assert neighbours.calls == []  # no free slot: no lookup and no second grade call
    assert len([c for c in recorder.calls if c.purpose == "grade"]) == 1


def test_no_neighbours_when_nothing_new_is_relevant() -> None:
    themis, recorder, neighbours = neighbour_agent([[]], {1: [BEFORE]})

    themis.grade({"question": "q", "candidates": [ARREST, REASONS, NOISE]})

    assert neighbours.calls == []
    assert len([c for c in recorder.calls if c.purpose == "grade"]) == 1


class FakeJudgments:
    def __init__(self, texts: dict[int, str]) -> None:
        self.texts = texts
        self.calls: list[list[int]] = []

    def __call__(self, ids: Sequence[int]) -> list[str]:
        self.calls.append(list(ids))
        return [self.texts[i] for i in ids]


def statute_agent(texts: dict[int, str]) -> tuple[Agent, FakeJudgments]:
    search = FakeSearch({"arrest without warrant cognisable offence": [ARREST, REASONS, NOISE]})
    llm = Recording(FakeProvider(scripted()), MemoryRecorder())
    judgments = FakeJudgments(texts)
    themis = Agent(llm, search, Verifier(OverlapNLI()), judgment_texts=judgments)
    return themis, judgments


def test_declines_when_no_cited_judgment_mentions_the_act_the_question_names() -> None:
    # u08: a true, fully supported answer from judgments about another statute
    themis, judgments = statute_agent({1: "Code of Criminal Procedure", 2: "the CrPC"})

    result = themis.ask("Can the police arrest without a warrant under the Telecommunications Act?")

    assert judgments.calls == [[1, 2]]
    assert result.status == "declined"
    assert result.text.startswith("Themis couldn't find a judgment on the Telecommunications Act")
    assert result.reason == "no cited judgment mentions the Telecommunications Act"
    assert all(c.supported for c in result.checks)


def test_answers_when_a_cited_judgment_mentions_the_act_in_other_words() -> None:
    themis, _ = statute_agent({1: "an offence under the I.P.C.", 2: "the Indian Penal Code"})

    result = themis.ask("Can the police arrest without a warrant under the Indian Penal Code?")

    assert result.status == "answered"


def test_questions_naming_no_statute_never_look_up_judgments() -> None:
    themis, judgments = statute_agent({})

    result = themis.ask("Can the police arrest someone without a warrant?")

    assert result.status == "answered"
    assert judgments.calls == []


def test_a_question_naming_another_countrys_law_is_declined_without_a_model_call() -> None:
    search = FakeSearch({})
    themis, recorder = agent(scripted(), search)

    result = themis.ask("What is the punishment for shoplifting in California?")

    assert result.status == "declined"
    assert result.text.startswith('This is about another country\'s law ("in California").')
    assert "in California" in result.reason
    assert search.calls == []
    assert recorder.calls == []  # not even the classifier (#99)
