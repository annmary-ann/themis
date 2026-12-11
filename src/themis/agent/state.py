"""What flows through the agent graph (#18): typed state, passages and the final result."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypedDict

from themis.retrieval.base import SearchFilters
from themis.verify.checks import Check

Audience = Literal["general", "student", "practitioner"]


@dataclass(frozen=True, slots=True)
class Passage:
    """A retrieved paragraph as the agent sees it."""

    paragraph_id: int
    anchor: str  # "[A v. B, 2022 INSC 300, para 12]"
    text: str


# (query, filters, limit) -> passages, best first. Wraps a Retriever and the database.
Search = Callable[[str, SearchFilters, int], Sequence[Passage]]

# paragraph ids -> the paragraphs either side of each, in the same judgment (#77).
Neighbours = Callable[[Sequence[int]], Mapping[int, Sequence[Passage]]]

# paragraph ids -> the whole text of each judgment they come from (#79).
JudgmentTexts = Callable[[Sequence[int]], Sequence[str]]


@dataclass(frozen=True, slots=True)
class Citation:
    label: str  # "S3", as the draft cites it
    paragraph_id: int
    anchor: str


@dataclass(slots=True)
class AgentResult:
    status: Literal["answered", "declined"]
    text: str
    citations: list[Citation] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)  # every search query tried
    reason: str = ""  # why it declined, or notes (e.g. citations removed)
    checks: list[Check] = field(default_factory=list)  # every verification decision (#19)
    # The text laid out for its audience (themis.agent.present); the same sentences.
    display: str = ""

    def __post_init__(self) -> None:
        if not self.display:
            self.display = self.text


class AgentState(TypedDict, total=False):
    question: str
    audience: Audience
    in_scope: bool
    scope_reason: str
    filters: SearchFilters
    queries: list[str]  # queries for the current attempt
    tried: list[str]  # all queries tried so far
    attempt: int
    candidates: list[Passage]
    relevant: list[Passage]
    draft: str  # the model's answer before verification
    first_draft: str  # the first draft, when it was re-asked for citations (#72)
    checks: list[Check]  # set by verify; kept on the result whether it answers or declines
    off_topic: bool  # verify found the kept text doesn't answer the question (#74)
    context_only: bool  # all that was kept reports a lower court's or a party's view (#101)
    foreign: str  # words naming another country's law, found before classifying (#99)
    missing_statute: str  # the Act the question names that no cited judgment mentions (#79)
    result: AgentResult
