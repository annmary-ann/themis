"""Full-text search over paragraphs with Postgres (tsvector, GIN, ts_rank_cd).

How a query runs (ADR-0010):

1. **Analyse.** Postgres stems the query with the same English configuration as the
   index; legal stop words are dropped (``themis.retrieval.stopwords``). Quoted text is a
   phrase: its words must appear in order, and a dropped word keeps its gap, so
   "Supreme Court" matches although "court" isn't indexed.
2. **Match, strict first.** Phrases are always required. Of the loose terms, a paragraph
   must contain at least ``k``: first all of them, then one fewer, and so on, stopping at
   the first level with ``limit`` results and never going below half the terms. Asking
   for any single term would match most of the corpus and rank all of it, which is what
   makes OR search slow (99 ms for one query on 2022 alone).
3. **Rank** the matches with every term and phrase (ts_rank_cd, normalised by paragraph
   length), so paragraphs matching more of the query rank higher.

Postgres ranking has no IDF; legal stop words remove the worst offenders, and hybrid
fusion and the reranker (#14, #15) do the rest.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import Connection, text

from themis.retrieval.base import NO_FILTERS, Hit, SearchFilters
from themis.retrieval.stopwords import LEGAL_STOP_LEXEMES

# More loose terms than this and the combinations grow too fast; the rest still rank.
MAX_MATCH_TERMS = 8
# ts_rank_cd normalisation: divide by 1 + log(paragraph length in words).
RANK_NORMALISATION = 1
_QUOTED = re.compile(r'"([^"]+)"|“([^”]+)”')
_STOP = frozenset(LEGAL_STOP_LEXEMES)


@dataclass(frozen=True, slots=True)
class Analysed:
    """A query reduced to index lexemes."""

    terms: tuple[str, ...]  # loose terms, in first-seen order, deduplicated
    phrases: tuple[tuple[tuple[str, int], ...], ...]  # (lexeme, position) per phrase word

    @property
    def empty(self) -> bool:
        return not self.terms and not self.phrases


# Postgres's view of some text: lexeme -> positions (1-based word numbers).
Lexemes = dict[str, list[int]]


def analyse_text(conn: Connection, value: str) -> Lexemes:
    rows = conn.execute(
        text("SELECT lexeme, positions FROM unnest(to_tsvector('english', :t))"), {"t": value}
    )
    return {row.lexeme: list(row.positions or []) for row in rows}


def analyse(query: str, lexemes_of: Any) -> Analysed:
    """Split ``query`` into phrases and loose terms. ``lexemes_of(text) -> Lexemes``."""
    phrases = []
    for match in _QUOTED.finditer(query):
        found = lexemes_of(match.group(1) or match.group(2))
        words = sorted(
            ((lexeme, pos) for lexeme, positions in found.items() for pos in positions),
            key=lambda item: item[1],
        )
        kept = tuple((lexeme, pos) for lexeme, pos in words if lexeme not in _STOP)
        if kept:
            phrases.append(kept)
    loose = _QUOTED.sub(" ", query)
    found = lexemes_of(loose)
    ordered = sorted(found, key=lambda lexeme: min(found[lexeme]) if found[lexeme] else 0)
    terms = tuple(lexeme for lexeme in ordered if lexeme not in _STOP)
    return Analysed(terms, tuple(phrases))


def _quote(lexeme: str) -> str:
    return "'" + lexeme.replace("\\", "\\\\").replace("'", "''") + "'"


def phrase_query(words: Sequence[tuple[str, int]]) -> str:
    """ "anticipatory bail" -> 'anticipatori' <-> 'bail'; gaps keep their distance."""
    parts = [_quote(words[0][0])]
    for (_, before), (lexeme, at) in itertools.pairwise(words):
        parts.append(f"<{at - before}>" if at - before != 1 else "<->")
        parts.append(_quote(lexeme))
    return "(" + " ".join(parts) + ")"


def at_least(terms: Sequence[str], k: int) -> str:
    """tsquery text for "at least k of these terms"."""
    if k >= len(terms):
        return "(" + " & ".join(_quote(t) for t in terms) + ")"
    clauses = (" & ".join(_quote(t) for t in combo) for combo in itertools.combinations(terms, k))
    return "(" + " | ".join(f"({c})" for c in clauses) + ")"


@dataclass(frozen=True, slots=True)
class QueryPlan:
    rank: str  # every term and phrase, OR-ed: ranks the matches
    levels: list[tuple[int, str]] = field(default_factory=list)  # (k, match query), strict first


def plan(analysed: Analysed) -> QueryPlan:
    phrases = [phrase_query(p) for p in analysed.phrases]
    terms = list(analysed.terms)
    rank = " | ".join(phrases + [_quote(t) for t in terms])
    required = " & ".join(phrases)
    match_terms = terms[:MAX_MATCH_TERMS]
    if not match_terms:
        return QueryPlan(rank, [(0, required)])
    lowest = 1 if len(match_terms) <= 2 else math.ceil(len(match_terms) / 2)
    if phrases:
        lowest = 0  # the phrases already make the match specific
    levels = []
    for k in range(len(match_terms), lowest - 1, -1):
        loose = at_least(match_terms, k) if k else ""
        levels.append((k, " & ".join(q for q in (required, loose) if q)))
    return QueryPlan(rank, levels)


def _filter_sql(filters: SearchFilters, params: dict[str, Any]) -> tuple[str, str]:
    """(extra FROM, extra WHERE) for the filters, filling in their parameters."""
    joins, conditions = "", []
    if filters.needs_judgments:
        joins = " JOIN judgments j ON j.id = p.judgment_id"
        if filters.year_from is not None:
            conditions.append("j.year >= :year_from")
            params["year_from"] = filters.year_from
        if filters.year_to is not None:
            conditions.append("j.year <= :year_to")
            params["year_to"] = filters.year_to
        if filters.judges:
            conditions.append("j.bench && CAST(:judges AS text[])")
            params["judges"] = [j.upper() for j in filters.judges]
    if filters.statute is not None:
        subquery, statute_params = filters.statute.paragraph_ids_sql()
        conditions.append(f"p.id IN ({subquery})")
        params.update(statute_params)
    where = "".join(f" AND {c}" for c in conditions)
    return joins, where


class FullTextRetriever:
    name = "fulltext"

    def search(
        self, conn: Connection, query: str, filters: SearchFilters = NO_FILTERS, limit: int = 20
    ) -> list[Hit]:
        analysed = analyse(query, lambda value: analyse_text(conn, value))
        if analysed.empty:
            return []
        query_plan = plan(analysed)
        params: dict[str, Any] = {"rank": query_plan.rank, "limit": limit}
        joins, where = _filter_sql(filters, params)
        sql = text(
            "SELECT p.id, p.judgment_id, "  # noqa: S608 (fixed fragments; values are bound)
            f"ts_rank_cd(p.search_vector, CAST(:rank AS tsquery), {RANK_NORMALISATION}) "
            f"AS score FROM paragraphs p{joins} "
            "WHERE p.kind <> 'preamble' AND p.search_vector @@ CAST(:match AS tsquery)"
            f"{where} ORDER BY score DESC, p.id LIMIT :limit"
        )
        # Plan each query for its actual values. After five runs psycopg prepares the
        # statement, and Postgres may then reuse one generic plan for every filter and
        # query: a judge-filtered search went from 30 ms to 280-400 ms (ADR-0010).
        conn.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))
        hits: list[Hit] = []
        for k, match in query_plan.levels:
            rows = conn.execute(sql, {**params, "match": match}).all()
            hits = [Hit(r.id, r.judgment_id, float(r.score), {"terms_required": k}) for r in rows]
            if len(hits) >= limit:
                break
        return hits
