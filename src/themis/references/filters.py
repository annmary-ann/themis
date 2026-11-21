"""Restrict search to paragraphs that cite a statute, optionally a particular provision.

Retrievers (vector now, full-text in #13) share this filter, so "Section 438 CrPC" means
the same thing in every strategy. Inferred references (ADR-0009: the judgment's dominant
statute standing in for "the Act") are left out unless asked for, because they are
markedly less precise than references whose statute the text names.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from themis.references.statutes import BY_ID


@dataclass(frozen=True, slots=True)
class StatuteFilter:
    statute: str  # a registry id ("crpc") or slug ("arms-act-1959")
    provision: str | None = None  # "438", or "13(1)(d)"; matches sub-provisions of "13"
    include_inferred: bool = False

    @property
    def label(self) -> str:
        name = BY_ID[self.statute].name if self.statute in BY_ID else self.statute
        return f"Section {self.provision} of {name}" if self.provision else name

    def _conditions(self) -> tuple[list[str], dict[str, Any]]:
        conditions = ["r.statute_id = :f_statute"]
        params: dict[str, Any] = {"f_statute": self.statute}
        if self.provision:
            # "13" matches 13, 13(1) and 13(1)(d); "13(1)(d)" matches only itself.
            column = "r.provision" if "(" in self.provision else "r.provision_base"
            conditions.append(f"{column} = :f_provision")
            params["f_provision"] = self.provision.replace(" ", "")
        if not self.include_inferred:
            conditions.append("r.resolution <> 'inferred'")
        return conditions, params

    def paragraph_ids_sql(self) -> tuple[str, dict[str, Any]]:
        """SQL selecting the ids of matching paragraphs, and its parameters."""
        conditions, params = self._conditions()
        sql = "SELECT r.paragraph_id FROM paragraph_references r WHERE " + " AND ".join(conditions)  # noqa: S608
        return sql, params

    def content_hashes_sql(self) -> tuple[str, dict[str, Any]]:
        """SQL selecting the content hashes of matching paragraphs, and its parameters."""
        conditions, params = self._conditions()
        sql = (
            "SELECT p.content_hash FROM paragraph_references r "  # noqa: S608
            "JOIN paragraphs p ON p.id = r.paragraph_id WHERE " + " AND ".join(conditions)
        )
        return sql, params
