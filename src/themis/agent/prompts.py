"""Prompts and the structured replies the agent asks for.

Kept short and explicit so they work on a small local model as well as a hosted one
(ADR-0003). Sources are shown to the model as S1, S2, ... so it never sees or invents
database ids; the agent maps labels back to paragraphs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from themis.agent.state import Audience, Passage
from themis.llm.base import Message

SCOPE = (
    "Themis answers questions about Indian law from judgments of the Supreme Court of "
    "India, 2015-2024."
)

# How much of each paragraph the grader reads: enough to judge, cheap enough to batch.
GRADE_CHARS = 700

# All the source text one draft or re-ask may carry (#32). Paragraphs run to 10,000
# words, so eight in full can pass any context window (t24 needed 10,502 tokens). About
# 5k tokens: with the draft and the instructions it fits THEMIS_OLLAMA_NUM_CTX=8192.
DRAFT_SOURCE_CHARS = 20_000
# Less room than this left: a further paragraph would be too short a cut to be of use.
MIN_CUT_CHARS = 400


Category = Literal["indian_law", "other_country", "not_legal", "services"]


class Classification(BaseModel):
    # The reason comes first so a small model reasons before it decides (#65).
    reason: str = Field(description="One sentence: what the question is about")
    category: Category = Field(
        description="indian_law, other_country, not_legal or services; if unsure, indian_law"
    )
    year_from: int | None = Field(None, description="Only if the question names a year range")
    year_to: int | None = Field(None, description="Only if the question names a year range")

    @property
    def in_scope(self) -> bool:
        return self.category == "indian_law"


class Queries(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


class Grades(BaseModel):
    relevant: list[str] = Field(description="Labels of sources that help answer, e.g. S2")


def classify(question: str) -> list[Message]:
    return [
        Message(
            "system",
            f"{SCOPE} Decide whether the user's question is in scope. First say in one "
            "sentence what it is about, then choose its category: indian_law for any "
            "question about law, rights, courts, tribunals, public bodies or legal "
            "procedure in India, including about a particular case, statute or "
            "organisation; other_country for another country's law or courts; not_legal "
            "for greetings and questions that aren't about law; services for requests to "
            "find a lawyer, draft a document or act for the user. If unsure, choose "
            "indian_law. Extract a year range only if the question asks about specific "
            "years. Reply in JSON.",
        ),
        Message("user", question),
    ]


def rewrite(question: str, tried: Sequence[str], found: int) -> list[Message]:
    retry = ""
    if tried:
        retry = (
            f" Earlier searches ({'; '.join(tried)}) found {found} useful paragraph(s): "
            "try different wording, the legal terms a judgment would use, or the statute "
            "involved."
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


def _sources(
    passages: Sequence[Passage], chars: int | None = None, budget: int | None = None
) -> str:
    """Numbered sources: each cut to ``chars``, and all of them to ``budget`` in total.
    Over budget, whole paragraphs go in by rank until one doesn't fit; that one is cut to
    the room left and the rest are left out. Labels keep their numbers either way, and the
    verifier still checks every citation against the full paragraph."""
    blocks = []
    room = budget
    for i, p in enumerate(passages, start=1):
        text = " ".join(p.text.split())
        if chars is not None and len(text) > chars:
            text = text[:chars] + " ..."
        if room is not None:
            if room < MIN_CUT_CHARS:
                break
            if len(text) > room:
                text = text[:room] + " ..."
            room -= len(text)
        blocks.append(f"[S{i}] {p.anchor}\n{text}")
    return "\n\n".join(blocks)


def _draft_sources(passages: Sequence[Passage]) -> str:
    return _sources(passages, budget=DRAFT_SOURCE_CHARS)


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
    "Use only the sources below, never outside knowledge. End every sentence that "
    "states the law or a fact with its own citation, before the full stop, like this: "
    # Placeholders, not an example sentence: a small model copied a sample sentence
    # into its answers (#67).
    "'<first point> [S1]. <second point> [S2].' "
    "Never put one citation after several sentences, and "
    "never leave such a sentence uncited; a sentence may cite several sources. Never "
    "cite a source for something it doesn't say. "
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
        Message("user", f"Question: {question}\n\nSources:\n\n{_draft_sources(passages)}"),
    ]


def recite(
    question: str, audience: Audience, passages: Sequence[Passage], answer: str
) -> list[Message]:
    """Ask once more when the draft left whole paragraphs uncited (#72). The rewrite goes
    through the same verifier, so this can only bring back sentences the sources support."""
    return [
        Message(
            "system",
            f"{SCOPE} The draft answer below is missing citations, so most of it would be "
            "removed before anyone reads it. Rewrite it: give every sentence that states "
            "the law or a fact the label of the source that says it, and drop any sentence "
            "no source supports. Don't add new points. "
            f"{STYLES[audience].instructions} {CITATION_RULES}",
        ),
        Message(
            "user",
            f"Question: {question}\n\nSources:\n\n{_draft_sources(passages)}\n\n"
            f"Draft answer to rewrite with citations:\n\n{answer}",
        ),
    ]
