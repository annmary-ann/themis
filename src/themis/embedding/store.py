"""Reading vectors back: nearest-neighbour search over paragraph_embeddings.

Each model with an HNSW index has a partial index on ``embedding::vector(<dim>)`` for
its own rows (migration 0005). A query is served by that index only if it uses the
same cast and the same ``model = ...`` filter, which is why the SQL is built here and
nowhere else. Models without an index are searched exactly (fine for comparisons on a
small subset, too slow for the full corpus).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sqlalchemy import Connection, text

from themis.embedding.base import Vectors
from themis.references.filters import StatuteFilter

# model -> (index name, dimension). Add a migration before adding a model here.
HNSW_INDEXES: dict[str, tuple[str, int]] = {
    "BAAI/bge-small-en-v1.5": ("ix_paragraph_embeddings_hnsw_bge_small", 384),
}
# How many candidates the HNSW search keeps while walking the graph (pgvector default 40).
EF_SEARCH = 100


@dataclass(frozen=True, slots=True)
class Hit:
    content_hash: str
    window_index: int
    distance: float  # cosine distance: 0 = same direction, 2 = opposite


def vector_literal(vector: Vectors) -> str:
    """A pgvector text literal, e.g. "[0.1,0.2]"."""
    return "[" + ",".join(f"{x:.7g}" for x in vector.reshape(-1).tolist()) + "]"


def search_sql(model: str, where: str = "") -> str:
    """Nearest-neighbour SQL for ``model``, with parameters :q (vector), :model and :k.

    ``where`` is an extra condition, such as a statute filter on content_hash.
    """
    indexed = HNSW_INDEXES.get(model)
    column = f"embedding::vector({indexed[1]})" if indexed else "embedding"
    cast = f"vector({indexed[1]})" if indexed else "vector"
    extra = f" AND {where}" if where else ""
    return (
        f"SELECT content_hash, window_index, {column} <=> CAST(:q AS {cast}) AS distance "  # noqa: S608
        f"FROM paragraph_embeddings WHERE model = :model{extra} "
        f"ORDER BY {column} <=> CAST(:q AS {cast}) LIMIT :k"
    )


def nearest(
    conn: Connection,
    model: str,
    query: Vectors,
    limit: int,
    statute: StatuteFilter | None = None,
    restrict: tuple[str, dict[str, Any]] | None = None,
) -> list[Hit]:
    """The ``limit`` paragraph texts closest to ``query``, best window per text.

    With ``statute``, only paragraphs citing that statute (or provision) are searched.
    ``restrict`` is any other (SQL selecting content hashes, its parameters), such as
    the paragraphs of one year or one judge. The HNSW index is still used: pgvector's
    iterative scan keeps walking the graph until enough rows pass the filter, rather
    than returning too few.
    """
    params: dict[str, object] = {"q": vector_literal(query), "model": model, "k": limit * 2}
    conditions = []
    if statute is not None:
        subquery, filter_params = statute.content_hashes_sql()
        conditions.append(f"content_hash IN ({subquery})")
        params.update(filter_params)
    if restrict is not None:
        conditions.append(f"content_hash IN ({restrict[0]})")
        params.update(restrict[1])
    where = " AND ".join(conditions)
    if model in HNSW_INDEXES:
        conn.execute(text(f"SET LOCAL hnsw.ef_search = {EF_SEARCH}"))
        if conditions:
            conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
    # Windows of one paragraph compete for places, so over-fetch and keep the best.
    rows = conn.execute(text(search_sql(model, where)), params)
    best: dict[str, Hit] = {}
    for row in rows:
        known = best.get(row.content_hash)
        if known is None or row.distance < known.distance:
            best[row.content_hash] = Hit(row.content_hash, row.window_index, row.distance)
    # relaxed_order may return rows slightly out of order; sort before trimming.
    return sorted(best.values(), key=lambda hit: hit.distance)[:limit]
