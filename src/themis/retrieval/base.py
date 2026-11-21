"""What every retrieval strategy shares: filters, hits, and the ``Retriever`` interface.

ADR-0002: full-text, vector, hybrid and reranked search all implement ``Retriever``, so
the eval harness (#16) compares them on equal terms and the agent doesn't care which one
it's given. A hit is always a citable paragraph.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from sqlalchemy import Connection

from themis.references.filters import StatuteFilter


@dataclass(frozen=True, slots=True)
class SearchFilters:
    year_from: int | None = None
    year_to: int | None = None
    # Judges on the bench, as the dataset spells them ("INDIRA BANERJEE"); any one matches.
    judges: tuple[str, ...] = ()
    statute: StatuteFilter | None = None

    @property
    def needs_judgments(self) -> bool:
        return self.year_from is not None or self.year_to is not None or bool(self.judges)


NO_FILTERS = SearchFilters()


@dataclass(frozen=True, slots=True)
class Hit:
    paragraph_id: int
    judgment_id: int
    score: float  # higher is better; only comparable within one strategy
    details: dict[str, object] = field(default_factory=dict, compare=False)


class Retriever(Protocol):
    name: str

    def search(
        self, conn: Connection, query: str, filters: SearchFilters = NO_FILTERS, limit: int = 20
    ) -> list[Hit]: ...
