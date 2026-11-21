"""Stage 4: embed paragraphs and store the vectors in pgvector.

Only the judgment's own paragraphs are embedded (numbered and unnumbered). Preambles
are the reporter's headnotes, not the court's words, and are never cited (ADR-0007).

Vectors are keyed by (model, content hash), so a text is embedded once per model however
many paragraphs share it, and a re-run embeds only texts it hasn't seen. Work is
committed in chunks, so an interrupted run resumes where it stopped.

Speed on CPU depends mostly on padding: a batch is padded to its longest input, so
each chunk's windows are sorted by length before batching. On a 4-core laptop this is
about 1.7x faster than batching in database order (see docs/data.md).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from sqlalchemy import Connection, Engine, Select, and_, exists, func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from themis.embedding.base import WINDOW_OVERLAP, Embedder, Window, plan_windows
from themis.embedding.store import HNSW_INDEXES
from themis.ingest.runs import finish_run, refresh_statistics, start_run
from themis.storage.tables import judgments, paragraph_embeddings, paragraphs

STAGE = "embeddings"
EMBEDDED_KINDS = ("numbered", "unnumbered")
# Paragraphs per transaction. Larger chunks sort better by length but lose more work
# if a run is interrupted.
CHUNK_PARAGRAPHS = 256

Progress = Callable[[int, int, float], None]  # (done, total, seconds so far)


@dataclass(slots=True)
class EmbedReport:
    run_id: int
    model: str
    years: list[int]
    paragraphs: int = 0  # paragraphs in scope
    unique_texts: int = 0  # distinct texts among them
    already_embedded: int = 0
    embedded: int = 0
    windows: int = 0
    multi_window: int = 0  # texts longer than the model's input, cut into windows
    tokens: int = 0
    seconds: float = 0.0
    table_bytes: int = 0
    index_bytes: int | None = None

    @property
    def texts_per_second(self) -> float:
        return self.embedded / self.seconds if self.seconds else 0.0

    def summary(self) -> dict[str, object]:
        return {**asdict(self), "texts_per_second": round(self.texts_per_second, 2)}

    def to_markdown(self) -> str:
        mb = 1024 * 1024
        index = f"{self.index_bytes / mb:,.1f} MB" if self.index_bytes is not None else "none"
        years = f"{self.years[0]}-{self.years[-1]}" if len(self.years) > 1 else str(self.years[0])
        rows = [
            ("Paragraphs in scope", f"{self.paragraphs:,}"),
            ("Distinct texts", f"{self.unique_texts:,}"),
            ("Already embedded (skipped)", f"{self.already_embedded:,}"),
            ("Embedded now", f"{self.embedded:,}"),
            ("Windows (vectors written)", f"{self.windows:,}"),
            ("Texts cut into windows", f"{self.multi_window:,}"),
            ("Tokens embedded", f"{self.tokens:,}"),
            ("Time", f"{self.seconds:,.0f} s"),
            ("Throughput", f"{self.texts_per_second:,.1f} texts/s"),
            ("Embedding table (all models)", f"{self.table_bytes / mb:,.1f} MB"),
            ("HNSW index", index),
        ]
        lines = [f"Embeddings with `{self.model}`, years {years}, run {self.run_id}", ""]
        lines += ["| | |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows]
        return "\n".join(lines)


def _in_scope(years: Sequence[int]) -> Select[str, str]:
    return (
        select(paragraphs.c.content_hash, paragraphs.c.text)
        .join(judgments, judgments.c.id == paragraphs.c.judgment_id)
        .where(judgments.c.year.in_(years), paragraphs.c.kind.in_(EMBEDDED_KINDS))
    )


def _todo(years: Sequence[int], model: str) -> Select[str]:
    """Distinct content hashes in scope that have no vectors for ``model`` yet."""
    done = exists().where(
        and_(
            paragraph_embeddings.c.model == model,
            paragraph_embeddings.c.content_hash == paragraphs.c.content_hash,
        )
    )
    scope = _in_scope(years).where(~done).subquery()
    return select(scope.c.content_hash).distinct().order_by(scope.c.content_hash)


def _texts(conn: Connection, hashes: list[str]) -> list[tuple[str, str]]:
    """(hash, text) for each hash, once, even when several paragraphs share the text."""
    rows = conn.execute(
        select(paragraphs.c.content_hash, paragraphs.c.text).where(
            paragraphs.c.content_hash.in_(hashes)
        )
    )
    return list({row.content_hash: row.text for row in rows}.items())


def _embed_chunk(
    conn: Connection, embedder: Embedder, chunk: list[tuple[str, str]], run_id: int
) -> tuple[int, int, int]:
    """Embed and store one chunk. Returns (windows, multi-window texts, tokens)."""
    texts = [body for _, body in chunk]
    spans = embedder.token_spans(texts)
    overlap = min(WINDOW_OVERLAP, embedder.max_tokens // 4)
    planned: list[tuple[str, Window, str]] = []
    multi = 0
    for (content_hash, body), body_spans in zip(chunk, spans, strict=True):
        windows = plan_windows(len(body), body_spans, embedder.max_tokens, overlap)
        multi += len(windows) > 1
        planned += [(content_hash, w, body[w.char_start : w.char_end]) for w in windows]
    planned.sort(key=lambda item: item[1].tokens)  # similar lengths share a batch
    vectors = embedder.embed_documents([piece for _, _, piece in planned])
    rows = [
        {
            "model": embedder.name,
            "content_hash": content_hash,
            "window_index": window.index,
            "char_start": window.char_start,
            "char_end": window.char_end,
            "tokens": window.tokens,
            "embedding": vector,
            "run_id": run_id,
        }
        for (content_hash, window, _), vector in zip(planned, vectors, strict=True)
    ]
    conn.execute(pg_insert(paragraph_embeddings).on_conflict_do_nothing(), rows)
    return len(rows), multi, sum(window.tokens for _, window, _ in planned)


def _sizes(conn: Connection, model: str) -> tuple[int, int | None]:
    table = conn.scalar(text("SELECT pg_total_relation_size('paragraph_embeddings')"))
    indexed = HNSW_INDEXES.get(model)
    if indexed is None:
        return int(table or 0), None
    index = conn.scalar(
        text("SELECT pg_relation_size(CAST(:name AS regclass))"), {"name": indexed[0]}
    )
    return int(table or 0), int(index or 0)


def embed_paragraphs(
    engine: Engine,
    embedder: Embedder,
    years: Sequence[int],
    chunk_size: int = CHUNK_PARAGRAPHS,
    progress: Progress | None = None,
) -> EmbedReport:
    """Embed every paragraph text in the given years that isn't embedded yet."""
    indexed = HNSW_INDEXES.get(embedder.name)
    if indexed and indexed[1] != embedder.dim:
        msg = f"{embedder.name} gives {embedder.dim}-d vectors but its index expects {indexed[1]}"
        raise ValueError(msg)
    years = sorted(years)
    run_id = start_run(engine, STAGE, {"years": years, "model": embedder.name})
    report = EmbedReport(run_id=run_id, model=embedder.name, years=years)
    started = time.perf_counter()
    try:
        with engine.connect() as conn:
            scope = _in_scope(years).subquery()
            counts = conn.execute(
                select(func.count(), func.count(scope.c.content_hash.distinct()))
            ).one()
            report.paragraphs, report.unique_texts = counts[0], counts[1]
            # Hashes only: the texts are read a chunk at a time to keep memory flat.
            todo = list(conn.scalars(_todo(years, embedder.name)))
        report.already_embedded = report.unique_texts - len(todo)
        for begin in range(0, len(todo), chunk_size):
            with engine.begin() as conn:
                chunk = _texts(conn, todo[begin : begin + chunk_size])
                windows, multi, tokens = _embed_chunk(conn, embedder, chunk, run_id)
            report.embedded += len(chunk)
            report.windows += windows
            report.multi_window += multi
            report.tokens += tokens
            if progress:
                progress(report.embedded, len(todo), time.perf_counter() - started)
        report.seconds = time.perf_counter() - started
        with engine.connect() as conn:
            report.table_bytes, report.index_bytes = _sizes(conn, embedder.name)
    except Exception as exc:
        report.seconds = time.perf_counter() - started
        finish_run(engine, run_id, "failed", report.summary(), error=repr(exc))
        raise
    if report.embedded:
        refresh_statistics(engine, "paragraph_embeddings")
    finish_run(engine, run_id, "succeeded", report.summary())
    return report
