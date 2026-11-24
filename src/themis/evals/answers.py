"""The answer eval set (#23): 100 questions with reference answers and gold paragraphs.

``evals/answers.jsonl`` holds one question per line (see ``docs/evals.md``). 85 have a
reference answer and the paragraphs that support it; 15 should be declined, either
because they are out of scope or because the corpus has nothing on them. Gold
paragraphs are keyed by judgment path and ordinal plus a content-hash prefix, like the
retrieval set (#16), so a re-split paragraph shows up as stale instead of being scored
against different text.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import Connection

from themis.agent.state import Audience
from themis.evals.retrieval import HASH_PREFIX, ParagraphKey, find_paragraphs, load_paragraphs

VERSION = "1"  # bump when questions, references or gold change in a way scores would see
DEFAULT_PATH = Path("evals/answers.jsonl")

QuestionType = Literal["holding", "statute", "comparison", "doctrine", "facts", "unanswerable"]
DeclineReason = Literal["out_of_scope", "not_in_corpus"]


class Gold(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source_path: str
    ordinal: int = Field(ge=0)
    label: str | None
    content_sha: str = Field(min_length=HASH_PREFIX, max_length=HASH_PREFIX)
    citation: str | None

    @property
    def key(self) -> ParagraphKey:
        return ParagraphKey(self.source_path, self.ordinal)


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z]\d{2}$")
    question: str = Field(min_length=10)
    audience: Audience
    type: QuestionType
    expect: Literal["answer", "decline"]
    reference: str = Field(min_length=10, description="Reference answer, or why to decline")
    key_points: list[str]
    gold: list[Gold]
    years: tuple[int, int] | None = Field(description="Where the gold paragraphs come from")
    decline_reason: DeclineReason | None = None
    retrieval_id: str | None = Field(None, description="The same question in evals/retrieval")
    reviewed: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.expect == "answer":
            if self.type == "unanswerable" or self.decline_reason is not None:
                raise ValueError(f"{self.id}: an answerable question can't have a decline reason")
            if not self.gold or len(self.key_points) < 2:
                raise ValueError(f"{self.id}: needs gold paragraphs and at least two key points")
        else:
            if self.type != "unanswerable" or self.decline_reason is None:
                raise ValueError(f"{self.id}: a decline question needs type and decline_reason")
            if self.gold or self.key_points:
                raise ValueError(f"{self.id}: a decline question has no gold or key points")
        return self


def load(path: Path = DEFAULT_PATH) -> list[Question]:
    questions = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                questions.append(Question.model_validate(json.loads(line)))
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    ids = Counter(q.id for q in questions)
    if duplicates := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"{path}: duplicate ids {duplicates}")
    return questions


def summary(questions: Sequence[Question]) -> dict[str, dict[str, int]]:
    return {
        "type": dict(Counter(q.type for q in questions)),
        "audience": dict(Counter(q.audience for q in questions)),
        "expect": dict(Counter(q.expect for q in questions)),
        "decline_reason": dict(Counter(q.decline_reason for q in questions if q.decline_reason)),
        "reviewed": dict(Counter("yes" if q.reviewed else "no" for q in questions)),
    }


def stale_gold(conn: Connection, questions: Sequence[Question]) -> list[tuple[str, Gold]]:
    """Gold paragraphs missing from the database or whose text has changed since labelling."""
    golds = [(q.id, g) for q in questions for g in q.gold]
    ids = find_paragraphs(conn, [g.key for _, g in golds])
    stored = load_paragraphs(conn, ids.values())
    return [
        (qid, g)
        for qid, g in golds
        if g.key not in ids or stored[ids[g.key]].content_sha != g.content_sha
    ]
