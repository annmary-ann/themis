"""Request and response bodies of the API (#20). They make up the OpenAPI document."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from themis.agent.state import Audience


class AskRequest(BaseModel):
    question: str = Field(
        min_length=3, max_length=2000, examples=["Can the police arrest someone without a warrant?"]
    )
    audience: Audience = Field(
        default="general",
        description="Who the answer is written for (ADR-0005). Retrieval and citation "
        "verification are the same for every audience.",
    )


class ParagraphRef(BaseModel):
    """Where a paragraph sits, enough to open it with the paragraph endpoints."""

    paragraph_id: int
    judgment_id: int
    anchor: str = Field(examples=["[Satender v. CBI, 2022 INSC 735, para 12]"])
    kind: str = Field(description="numbered, unnumbered or preamble")
    label: str | None = Field(description="The paragraph number as printed, e.g. 12 or 2.1")
    opinion: int = Field(description="1 for the lead opinion; separate opinions count from 2")
    opinion_label: str | None = None
    url: str = Field(description="This paragraph in the API")


class Paragraph(ParagraphRef):
    title: str
    neutral_citation: str | None
    page_start: int
    page_end: int
    text: str


class OpinionSummary(BaseModel):
    opinion: int
    label: str | None
    paragraphs: int


class Judgment(BaseModel):
    id: int
    title: str
    neutral_citation: str | None
    report_citation: str | None
    year: int
    decision_date: date | None
    bench: list[str]
    petitioner: str | None
    respondent: str | None
    disposal_nature: str | None
    headnote: str | None
    paragraphs: int
    opinions: list[OpinionSummary]


class SearchHit(ParagraphRef):
    rank: int
    score: float = Field(description="Higher is better; comparable only within one strategy")
    title: str
    neutral_citation: str | None
    year: int
    snippet: str = Field(description="The paragraph's first 300 characters")


class SearchResults(BaseModel):
    query: str
    strategy: str
    hits: list[SearchHit]
    took_ms: float


class Citation(BaseModel):
    label: str = Field(description="S1, S2 ... as the answer text cites it")
    paragraph: ParagraphRef


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    checks: dict[str, str] = Field(
        default_factory=dict, description="Each dependency: ok or why not"
    )


class FieldError(BaseModel):
    field: str = Field(examples=["question"])
    message: str = Field(examples=["String should have at least 3 characters"])


class Problem(BaseModel):
    """Every error (RFC 9457, application/problem+json)."""

    type: str = "about:blank"
    title: str = Field(examples=["Too Many Requests"])
    status: int = Field(examples=[429])
    code: str = Field(
        description="Stable, for programs: unauthorized, rate_limited, invalid_request, "
        "not_found, body_too_large, no_language_model, query_timeout, "
        "database_unavailable, internal_error",
        examples=["rate_limited"],
    )
    detail: str = Field(description="For people")
    request_id: str = Field(description="Also in the X-Request-ID header; quote it")
    errors: list[FieldError] | None = Field(None, description="Only for invalid_request")
