"""Vector search over paragraph embeddings (pgvector HNSW), with the shared filters.

How a query runs (ADR-0011):

1. **Embed** the question with the same model that embedded the corpus (its query
   prefix included, ADR-0008).
2. **Find the nearest texts.** Vectors are stored per distinct paragraph text
   (``content_hash``), not per paragraph, and long texts have several windows; the best
   window stands for its text. Filters become a content-hash restriction that the
   HNSW scan checks as it walks the graph (iterative scan), so a filtered search still
   uses the index and still returns ``limit`` texts when enough exist.
3. **Map texts back to paragraphs.** A text that appears in more than one judgment
   (a repeated order, say) yields every paragraph that passes the filters, all with the
   text's score.

Only judgments whose paragraphs have been embedded can be found. On the dev corpus that
is 2022; see docs/data.md for coverage.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import Connection, text

from themis.embedding.base import Embedder
from themis.embedding.store import nearest
from themis.retrieval.base import NO_FILTERS, Hit, SearchFilters, filter_sql


class VectorRetriever:
    name = "vector"

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder

    @property
    def model(self) -> str:
        return self._embedder.name

    def search(
        self, conn: Connection, query: str, filters: SearchFilters = NO_FILTERS, limit: int = 20
    ) -> list[Hit]:
        if not query.strip():
            return []
        vector = self._embedder.embed_query(query)
        params: dict[str, Any] = {}
        joins, where = filter_sql(filters, params)
        # Same plan-per-query reasoning as full-text search (ADR-0010).
        conn.execute(text("SET LOCAL plan_cache_mode = force_custom_plan"))
        restrict = None
        if where:
            restrict = (
                f"SELECT p.content_hash FROM paragraphs p{joins} "  # noqa: S608 (fixed fragments)
                f"WHERE p.kind <> 'preamble'{where}",
                params,
            )
        texts = nearest(conn, self.model, vector, limit, restrict=restrict)
        if not texts:
            return []
        rows = conn.execute(
            text(
                f"SELECT p.id, p.judgment_id, p.content_hash FROM paragraphs p{joins} "  # noqa: S608
                f"WHERE p.content_hash = ANY(:hashes) AND p.kind <> 'preamble'{where} "
                "ORDER BY p.id"
            ),
            {**params, "hashes": [t.content_hash for t in texts]},
        )
        by_hash: dict[str, list[tuple[int, int]]] = {}
        for row in rows:
            by_hash.setdefault(row.content_hash, []).append((row.id, row.judgment_id))
        hits: list[Hit] = []
        for found in texts:
            for paragraph_id, judgment_id in by_hash.get(found.content_hash, []):
                details: dict[str, object] = {
                    "distance": round(found.distance, 4),
                    "window": found.window_index,
                }
                hits.append(Hit(paragraph_id, judgment_id, 1.0 - found.distance, details))
        return hits[:limit]
