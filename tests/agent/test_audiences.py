"""Audiences change how an answer is written and laid out, never its evidence (ADR-0005)."""

import json
import re
from collections.abc import Sequence
from typing import get_args

import pytest

pytest.importorskip(
    "langgraph.graph",
    reason="langgraph can't load here (e.g. a blocked DLL); run poe test-docker",
    exc_type=ImportError,
)

from tests.agent.test_graph import ARREST, REASONS, FakeSearch, scripted
from tests.fakes import OverlapNLI
from themis.agent import prompts
from themis.agent.graph import Agent
from themis.agent.present import render
from themis.agent.state import Audience, Citation, Passage
from themis.llm.base import LLMProvider, Message, Params
from themis.llm.fake import FakeProvider
from themis.llm.wrappers import MemoryRecorder, Recording
from themis.verify.verifier import Verified, Verifier

AUDIENCES: tuple[Audience, ...] = get_args(Audience)
QUERY = "arrest without warrant cognisable offence"

# What a model might write for each audience from the same two sources.
WRITTEN = {
    "general": "Yes, police can arrest without a warrant under section 41 [S1]. "
    "The officer must record reasons for the arrest [S2].",
    "student": "Section 41 lets police arrest without warrant [S1]. "
    "The officer must also record reasons for arrest [S2].",
    "practitioner": "- Section 41 lets police arrest without warrant [S1].\n"
    "- The officer must record reasons for arrest [S2].",
}


class SpyVerifier(Verifier):
    """The real verifier, noting what it was asked to check and with which thresholds."""

    def __init__(self) -> None:
        super().__init__(OverlapNLI())
        self.seen: list[tuple[str, list[int], float, float]] = []

    def verify(self, draft: str, sources: Sequence[Passage], judge: LLMProvider) -> Verified:
        self.seen.append((draft, [p.paragraph_id for p in sources], self.pass_at, self.fail_below))
        return super().verify(draft, sources, judge)


def per_audience(messages: Sequence[Message], params: Params) -> str:
    """The scripted model, drafting in the style its prompt asks for."""
    system = messages[0].content
    for audience, style in prompts.STYLES.items():
        if style.instructions in system:
            return WRITTEN[audience]
    return scripted()(messages, params)


def run(reply, audience: Audience):  # type: ignore[no-untyped-def]
    provider = FakeProvider(reply)
    search = FakeSearch({QUERY: [ARREST, REASONS]})
    verifier = SpyVerifier()
    agent = Agent(Recording(provider, MemoryRecorder()), search, verifier)
    return (
        agent.ask("Can the police arrest without a warrant?", audience),
        provider,
        search,
        verifier,
    )


def draft_call(provider: FakeProvider) -> tuple[list[Message], Params]:
    return next(call for call in provider.calls if "[S1]" in call[0][0].content)


@pytest.mark.parametrize("audience", AUDIENCES)
def test_every_draft_prompt_carries_the_same_citation_rules(audience: Audience) -> None:
    system = prompts.draft("Q?", audience, [ARREST])[0].content

    assert prompts.CITATION_RULES in system
    assert prompts.STYLES[audience].instructions in system
    others = [a for a in AUDIENCES if a != audience]
    assert all(prompts.STYLES[a].instructions not in system for a in others)


def test_styles_differ_and_each_has_its_own_length() -> None:
    styles = [prompts.STYLES[a] for a in AUDIENCES]

    assert len({s.instructions for s in styles}) == 3
    assert prompts.STYLES["general"].max_tokens < prompts.STYLES["student"].max_tokens
    for audience in AUDIENCES:
        _, provider, _, _ = run(per_audience, audience)
        assert draft_call(provider)[1].max_tokens == prompts.STYLES[audience].max_tokens


def test_retrieval_and_verification_are_identical_for_every_audience() -> None:
    runs = [run(scripted(), audience) for audience in AUDIENCES]

    searches = [search.calls for _, _, search, _ in runs]
    seen = [verifier.seen for _, _, _, verifier in runs]
    assert searches[0] == searches[1] == searches[2]
    assert seen[0] == seen[1] == seen[2]  # same draft, same sources, same thresholds
    assert seen[0][0][2:] == (0.7, 0.2)
    checks = [[(c.label, c.method, c.supported) for c in result.checks] for result, *_ in runs]
    assert checks[0] == checks[1] == checks[2]
    # Only the draft prompt differs between audiences.
    prompts_by_step = [[m[0].content for m, _ in provider.calls] for _, provider, _, _ in runs]
    for step in range(len(prompts_by_step[0]) - 1):
        if "[S1]" not in prompts_by_step[0][step]:
            assert prompts_by_step[0][step] == prompts_by_step[1][step] == prompts_by_step[2][step]


def test_the_same_question_gets_three_different_answers_all_verified() -> None:
    results = {audience: run(per_audience, audience)[0] for audience in AUDIENCES}

    assert len({r.text for r in results.values()}) == 3
    for audience, result in results.items():
        assert result.status == "answered", audience
        assert result.text == WRITTEN[audience]  # nothing had to be removed
        assert all(c.supported for c in result.checks)
        assert {c.paragraph_id for c in result.citations} == {1, 2}
    assert "Sources:" in results["general"].display
    assert ARREST.anchor in results["practitioner"].display


def test_a_simplified_sentence_that_overstates_is_removed_like_any_other() -> None:
    overstated = (
        "Police can always arrest anyone, anywhere, for anything [S1]. "
        + WRITTEN["general"].split(". ", 1)[1]
    )

    result, *_ = run(lambda m, p: overstated if "[S1]" in m[0].content else per_audience(m, p),
                     "general")  # fmt: skip

    assert "always" not in result.text
    assert result.text == "The officer must record reasons for the arrest [S2]."


# ---------- layout ----------

CITES = [
    Citation("S2", 2, "[A v. State, 2022 INSC 1, para 21]"),
    Citation("S5", 5, "[B v. C, 2022 INSC 2, para 9]"),
]
TEXT = "Reasons must be recorded [S5]. Arrest needs reasons [S2] [S5]."


def test_general_and_student_number_sources_in_reading_order_with_a_list() -> None:
    for audience in ("general", "student"):
        shown = render(TEXT, CITES, audience)

        assert shown == (
            "Reasons must be recorded [1]. Arrest needs reasons [2] [1].\n\n"
            "Sources:\n[1] B v. C, 2022 INSC 2, para 9\n[2] A v. State, 2022 INSC 1, para 21"
        )


def test_practitioners_get_full_pinpoints_inline() -> None:
    shown = render(TEXT, CITES, "practitioner")

    assert shown == (
        "Reasons must be recorded [B v. C, 2022 INSC 2, para 9]. Arrest needs reasons "
        "[A v. State, 2022 INSC 1, para 21] [B v. C, 2022 INSC 2, para 9]."
    )


@pytest.mark.parametrize("audience", AUDIENCES)
def test_layout_never_changes_the_words(audience: Audience) -> None:
    shown = render(TEXT, CITES, audience).split("\n\nSources:")[0]

    def words(text: str) -> str:
        return re.sub(r"\s*\[[^\]]*\]", "", text)

    assert words(shown) == words(TEXT)


def test_an_answer_without_citations_has_no_sources_list() -> None:
    assert render("The sources don't settle this.", [], "general") == (
        "The sources don't settle this."
    )


def test_the_api_reply_schema_is_unchanged_by_audience() -> None:
    # The audience is a request field only; responses have the same shape for all three.
    from themis.api.schemas import AskRequest

    assert json.loads(AskRequest(question="Bail?").model_dump_json())["audience"] == "general"
    with pytest.raises(ValueError, match="audience"):
        AskRequest(question="Bail?", audience="judge")


def _passage(n: int, chars: int) -> Passage:
    return Passage(n, f"[A v. B, 2020 INSC 1, para {n}]", f"p{n} " + "x" * (chars - 3))


def test_draft_sources_fit_the_budget_whole_paragraphs_first() -> None:
    """Eight long paragraphs overflowed the model's context (#32): the draft gets whole
    paragraphs by rank, the first that doesn't fit is cut, and labels keep their numbers."""
    budget = prompts.DRAFT_SOURCE_CHARS
    passages = [_passage(1, 6000), _passage(2, 6000), _passage(3, 12000), _passage(4, 500)]
    for messages in (
        prompts.draft("Q?", "general", passages),
        prompts.recite("Q?", "general", passages, "A draft."),
    ):
        user = messages[1].content
        assert "[S1]" in user
        assert "[S2]" in user
        assert "[S3]" in user
        assert "[S4]" not in user  # nothing goes in after the cut
        s3 = user.split("[S3] ")[1].split("\n", 1)[1].split("\n\n")[0]
        assert s3.endswith(" ...")
        assert len(s3) == budget - 12000 + len(" ...")
        assert sum(len(p.text) for p in passages[:2]) + len(s3) <= budget + len(" ...")


def test_draft_sources_under_budget_are_unchanged() -> None:
    passages = [_passage(1, 800), _passage(2, 900)]
    user = prompts.draft("Q?", "general", passages)[1].content
    assert passages[0].text in user
    assert passages[1].text in user
    assert " ..." not in user


def test_one_paragraph_longer_than_the_budget_is_cut_not_dropped() -> None:
    user = prompts.draft("Q?", "general", [_passage(1, 60000)])[1].content
    assert "[S1]" in user
    assert user.endswith(" ...")
    assert len(user) < prompts.DRAFT_SOURCE_CHARS + 500
