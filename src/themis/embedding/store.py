"""Reading vectors back: nearest-neighbour search over paragraph_embeddings.

Each model with an HNSW index has a partial index on ``embedding::vector(<dim>)`` for
its own rows (migration 0005). A query is served by that index only if it uses the
same cast and the same ``model = ...`` filter, which is why the SQL is built here and
nowhere else. Models without an index are searched exactly (fine for comparisons on a
small subset, too slow for the full corpus).
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Connection, text

from themis.embedding.base import Vectors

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


def search_sql(model: str) -> str:
    """Nearest-neighbour SQL for ``model``, with parameters :q (vector), :model and :k."""
    indexed = HNSW_INDEXES.get(model)
    column = f"embedding::vector({indexed[1]})" if indexed else "embedding"
    cast = f"vector({indexed[1]})" if indexed else "vector"
    return (
        f"SELECT content_hash, window_index, {column} <=> CAST(:q AS {cast}) AS distance "  # noqa: S608
        "FROM paragraph_embeddings WHERE model = :model "
        f"ORDER BY {column} <=> CAST(:q AS {cast}) LIMIT :k"
    )


def nearest(conn: Connection, model: str, query: Vectors, limit: int) -> list[Hit]:
    """The ``limit`` paragraph texts closest to ``query``, best window per text."""
    if model in HNSW_INDEXES:
        conn.execute(text(f"SET LOCAL hnsw.ef_search = {EF_SEARCH}"))
    rows = conn.execute(
        text(search_sql(model)),
        # Windows of one paragraph compete for places, so over-fetch and keep the best.
        {"q": vector_literal(query), "model": model, "k": limit * 2},
    )
    best: dict[str, Hit] = {}
    for row in rows:
        if row.content_hash not in best:
            best[row.content_hash] = Hit(row.content_hash, row.window_index, row.distance)
    return list(best.values())[:limit]
