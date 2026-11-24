"""Prompts and the structured replies the agent asks for.

Kept short and explicit so they work on a small local model as well as a hosted one
(ADR-0003). Sources are shown to the model as S1, S2, ... so it never sees or invents
database ids; the agent maps labels back to paragraphs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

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


# The same for every audience (ADR-0005): only the style below changes with the audience.
CITATION_RULES = (
    "Use only the sources below, never outside knowledge. After every sentence that "
    "states the law or a fact from a source, cite it as [S1], [S2] and so on; a "
    "sentence may cite several. Never cite a source for something it doesn't say. "
    "Every sentence is checked against the paragraphs it cites and removed if they "
    "don't support it, so keep each sentence to what its sources say: make the words "
    "simpler if you need to, never the meaning, and keep the conditions and exceptions "
    "a rule depends on. If the sources only partly answer the question, say what they "
    "do and don't settle. Don't use headings."
)


@dataclass(frozen=True, slots=True)
class Style:
    instructions: str
    max_tokens: int  # room for the answer; a cap, not a target


STYLES: dict[Audience, Style] = {
    "general": Style(
        "Write for someone with no legal training. Use plain words and short "
        "sentences, no Latin, and no section numbers unless the person needs them to "
        "act. When a legal term is unavoidable, say what it means in the same sentence, "
        "using what the sources say about it. Start with a direct answer to the "
        "question in one or two "
        "sentences, then explain what it depends on. About 120 to 250 words.",
        max_tokens=600,
    ),
    "student": Style(
        "Write for a law student. Start with the holding: what the court decided and "
        "the rule it laid down. Then explain the reasoning: the provision, how the court "
        "read it, and the earlier decisions it relied on or distinguished. End with how "
        "the sources apply or limit the rule. Name cases and provisions in full the first "
        "time. Short paragraphs, about 250 to 450 words.",
        max_tokens=1000,
    ),
    "practitioner": Style(
        "Write for a practising advocate who will rely on the answer in court. Be dense "
        "and precise: the holding first, then the provision, the conditions and "
        "exceptions, and how the court treated earlier authority. Say whether a "
        "statement is the court's ratio or an observation in passing when the source "
        "makes that clear. Use the court's own words for the operative rule. A short "
        "list (one cited point per line, starting with '- ') is fine. About 150 to 350 "
        "words.",
        max_tokens=800,
    ),
}


def draft(question: str, audience: Audience, passages: Sequence[Passage]) -> list[Message]:
    return [
        Message(
            "system",
            f"{SCOPE} Answer the question. {STYLES[audience].instructions} {CITATION_RULES}",
        ),
        Message("user", f"Question: {question}\n\nSources:\n\n{_sources(passages)}"),
    ]
