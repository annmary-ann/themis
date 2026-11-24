"""Prompts and the structured replies the agent asks for.

Kept short and explicit so they work on a small local model as well as a hosted one
(ADR-0003). Sources are shown to the model as S1, S2, ... so it never sees or invents
database ids; the agent maps labels back to paragraphs.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field

from themis.agent.state import Audience, Passage
from themis.llm.base import Message

SCOPE = (
    "Themis answers questions about Indian law from judgments of the Supreme Court of "
    "India, 2015-2024."
)

# How much of each paragraph the grader reads: enough to judge, cheap enough to batch.
GRADE_CHARS = 700


class Classification(BaseModel):
    in_scope: bool = Field(description="A question about Indian law the judgments could answer")
    reason: str = Field(description="One sentence: why it is or isn't in scope")
    year_from: int | None = Field(None, description="Only if the question names a year range")
    year_to: int | None = Field(None, description="Only if the question names a year range")


class Queries(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


class Grades(BaseModel):
    relevant: list[str] = Field(description="Labels of sources that help answer, e.g. S2")


def classify(question: str) -> list[Message]:
    return [
        Message(
            "system",
            f"{SCOPE} Decide whether the user's question is in scope: a question about "
            "Indian law, legal rights or procedure that Supreme Court judgments could "
            "answer. Greetings, other countries' law, and requests for a lawyer's personal "
            "services are out of scope. Extract a year range only if the question asks "
            "about specific years. Reply in JSON.",
        ),
        Message("user", question),
    ]


def rewrite(question: str, tried: Sequence[str], found: int) -> list[Message]:
    retry = ""
    if tried:
        retry = (
            f" Earlier searches ({'; '.join(tried)}) found {found} useful paragraph(s): "
            "try different wording, the legal terms a judgment would use, or the statute "
            "and section involved."
        )
    return [
        Message(
            "system",
            "Write 1 to 3 search queries that would find paragraphs of Indian Supreme "
            "Court judgments answering the question. Use the words a judge would write "
            "(legal terms, statute names and sections), not the user's phrasing."
            f"{retry} Reply in JSON.",
        ),
        Message("user", question),
    ]


def _sources(passages: Sequence[Passage], chars: int | None = None) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        text = " ".join(p.text.split())
        if chars is not None and len(text) > chars:
            text = text[:chars] + " ..."
        blocks.append(f"[S{i}] {p.anchor}\n{text}")
    return "\n\n".join(blocks)


def grade(question: str, passages: Sequence[Passage]) -> list[Message]:
    return [
        Message(
            "system",
            "For each source, decide whether it helps answer the question: it states the "
            "law, applies it, or decides the point asked about. A source that only "
            "mentions the same words is not relevant. Reply in JSON with the labels of "
            "the relevant sources.",
        ),
        Message("user", f"Question: {question}\n\nSources:\n\n{_sources(passages, GRADE_CHARS)}"),
    ]


STYLES: dict[Audience, str] = {
    # Placeholders until #37 tunes each audience; the citation rules are the same for all.
    "general": "Write for someone without legal training: plain words, short sentences, "
    "explain any legal term you must use.",
    "student": "Write for a law student: name the legal principle, the provision and the "
    "leading case, and explain how the court reasoned.",
    "practitioner": "Write for a practising advocate: precise, concise, with the holding, "
    "the provision and any conditions or exceptions.",
}


def draft(question: str, audience: Audience, passages: Sequence[Passage]) -> list[Message]:
    return [
        Message(
            "system",
            f"{SCOPE} Answer the question using only the sources below. "
            f"{STYLES[audience]} After every sentence that states the law or a fact from "
            "a source, cite it as [S1], [S2] and so on. Never cite a source for something "
            "it doesn't say, and don't use outside knowledge. Every sentence is checked "
            "against the paragraphs it cites and removed if they don't support it, so keep "
            "each sentence to what its sources say. If the sources only partly "
            "answer the question, say what they do and don't settle.",
        ),
        Message("user", f"Question: {question}\n\nSources:\n\n{_sources(passages)}"),
    ]
