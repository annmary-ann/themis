"""SQLAlchemy Core table definitions.

Alembic migrations are written by hand and must match these definitions; the
``test_schema_matches_migrations`` integration test checks that they do.
"""

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    Computed,
    Date,
    DateTime,
    Double,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    UniqueConstraint,
    cast,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

from themis.retrieval.stopwords import LEGAL_STOP_LEXEMES

metadata = MetaData()

ingest_runs = Table(
    "ingest_runs",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("stage", Text, nullable=False),
    Column("status", Text, nullable=False, server_default="running"),
    Column("params", JSONB, nullable=False, server_default="{}"),
    Column("stats", JSONB, nullable=False, server_default="{}"),
    Column("error", Text),
    Column("started_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("finished_at", DateTime(timezone=True)),
    CheckConstraint("status IN ('running', 'succeeded', 'failed')", name="ck_ingest_runs_status"),
)

ingest_source_files = Table(
    "ingest_source_files",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("key", Text, nullable=False),
    Column("etag", Text),
    Column("size_bytes", BigInteger, nullable=False),
    Column("fetched_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Index("ix_ingest_source_files_run_id", "run_id"),
)

judgments = Table(
    "judgments",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    # The dataset's own file stem, e.g. "2020_4_552_564". Unique, and names the PDF.
    Column("source_path", Text, nullable=False, unique=True),
    Column("year", SmallInteger, nullable=False),
    # e.g. "2020 INSC 395". Not unique: connected matters share one neutral citation.
    Column("neutral_citation", Text),
    Column("report_citation", Text),
    Column("cnr", Text),
    Column("title", Text, nullable=False),
    Column("petitioner", Text),
    Column("respondent", Text),
    Column("bench", ARRAY(Text), nullable=False, server_default="{}"),
    Column("decision_date", Date),
    Column("disposal_nature", Text),
    Column("languages", ARRAY(Text), nullable=False, server_default="{}"),
    Column("headnote", Text),
    Column("source_scraped_at", DateTime(timezone=True)),
    # Every source field except raw_html, as published, for traceability.
    Column("raw", JSONB, nullable=False),
    # Hash of the normalised record; an upsert only writes when it changes.
    Column("record_hash", Text, nullable=False),
    Column("first_run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("last_changed_run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Index("ix_judgments_year", "year"),
    Index("ix_judgments_decision_date", "decision_date"),
    Index("ix_judgments_neutral_citation", "neutral_citation"),
)

judgment_texts = Table(
    "judgment_texts",
    metadata,
    Column(
        "judgment_id",
        BigInteger,
        ForeignKey("judgments.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("status", Text, nullable=False),
    Column("page_count", Integer, nullable=False, server_default="0"),
    Column("char_count", Integer, nullable=False, server_default="0"),
    # Pages joined with a form feed (\f), as extracted. Cleaning happens in #9.
    Column("text", Text),
    Column("pdf_sha256", Text, nullable=False),
    Column("pdf_bytes", BigInteger, nullable=False),
    Column("extractor", Text, nullable=False),
    Column("error", Text),
    Column("first_run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("last_changed_run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("status IN ('ok', 'empty', 'error')", name="ck_judgment_texts_status"),
    Index("ix_judgment_texts_status", "status"),
)

judgment_splits = Table(
    "judgment_splits",
    metadata,
    Column(
        "judgment_id",
        BigInteger,
        ForeignKey("judgments.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    # SHA-256 of the judgment_texts.text this split was made from.
    Column("text_sha256", Text, nullable=False),
    Column("splitter_version", Text, nullable=False),
    Column("method", Text, nullable=False),
    Column("paragraph_count", Integer, nullable=False),
    Column("numbered_count", Integer, nullable=False),
    Column("max_number", Integer, nullable=False),
    Column("warnings", JSONB, nullable=False, server_default="[]"),
    Column("run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    # Separate opinions found (migration 0008, ADR-0013).
    Column("opinion_count", SmallInteger, nullable=False, server_default="1"),
    CheckConstraint("method IN ('numbered', 'fallback')", name="ck_judgment_splits_method"),
)

paragraphs = Table(
    "paragraphs",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column(
        "judgment_id",
        BigInteger,
        ForeignKey("judgments.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("ordinal", Integer, nullable=False),
    Column("kind", Text, nullable=False),
    # The judgment's own paragraph number, and how to cite it ("12", "2.1", "2b").
    Column("number", Integer),
    Column("label", Text),
    Column("text", Text, nullable=False),
    Column("page_start", Integer, nullable=False),
    Column("page_end", Integer, nullable=False),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("content_hash", Text, nullable=False),
    # Which opinion of the judgment (each numbers from 1) and who wrote it; the label is
    # set only when the judgment has several opinions (migration 0008, ADR-0013).
    Column("opinion", SmallInteger, nullable=False, server_default="1"),
    Column("opinion_label", Text),
    # Full-text vector, maintained by Postgres (migration 0007, ADR-0010).
    Column(
        "search_vector",
        TSVECTOR,
        Computed(
            "ts_delete(to_tsvector('english'::regconfig, text), '{"
            + ",".join(LEGAL_STOP_LEXEMES)
            + "}'::text[])",
            persisted=True,
        ),
    ),
    UniqueConstraint("judgment_id", "ordinal", name="uq_paragraphs_judgment_ordinal"),
    CheckConstraint("kind IN ('preamble', 'numbered', 'unnumbered')", name="ck_paragraphs_kind"),
    CheckConstraint("opinion >= 1", name="ck_paragraphs_opinion"),
    Index("ix_paragraphs_judgment_label", "judgment_id", "opinion", "label"),
    Index("ix_paragraphs_content_hash", "content_hash"),
    Index(
        "ix_paragraphs_search_vector",
        "search_vector",
        postgresql_using="gin",
        postgresql_where=text("kind <> 'preamble'"),
    ),
)

paragraph_embeddings = Table(
    "paragraph_embeddings",
    metadata,
    # Keyed by text, not paragraph id: paragraphs.content_hash joins back to the paragraphs.
    Column("model", Text, primary_key=True),
    Column("content_hash", Text, primary_key=True),
    # Paragraphs longer than the model's input limit get several overlapping windows.
    Column("window_index", SmallInteger, primary_key=True),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    Column("tokens", Integer, nullable=False),
    # Any dimension; each model's HNSW index casts to its own (migration 0005).
    Column("embedding", Vector(), nullable=False),
    Column("run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

# One partial HNSW index per model, cast to its dimension (see themis.embedding.store).
Index(
    "ix_paragraph_embeddings_hnsw_bge_small",
    cast(paragraph_embeddings.c.embedding, Vector(384)).label("embedding_384"),
    postgresql_using="hnsw",
    postgresql_ops={"embedding_384": "vector_cosine_ops"},
    postgresql_where=paragraph_embeddings.c.model == "BAAI/bge-small-en-v1.5",
)

judgment_references = Table(
    "judgment_references",
    metadata,
    Column(
        "judgment_id",
        BigInteger,
        ForeignKey("judgments.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    # SHA-256 over the judgment's (paragraph id, content hash) list: changes on re-split.
    Column("paragraphs_sha256", Text, nullable=False),
    Column("extractor_version", Text, nullable=False),
    Column("provision_count", Integer, nullable=False),
    Column("citation_count", Integer, nullable=False),
    Column("run_id", BigInteger, ForeignKey("ingest_runs.id"), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
)

paragraph_references = Table(
    "paragraph_references",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column(
        "paragraph_id",
        BigInteger,
        ForeignKey("paragraphs.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column(
        "judgment_id",
        BigInteger,
        ForeignKey("judgments.id", ondelete="CASCADE"),
        nullable=False,
    ),
    Column("kind", Text, nullable=False),
    # Provisions: registry id ("ipc") or slug ("arms-act-1959"); NULL when unresolved.
    Column("statute_id", Text),
    Column("statute_name", Text),
    Column("provision", Text),  # "13(1)(d)"
    Column("provision_base", Text),  # "13": what a filter on "Section 13" matches
    Column("resolution", Text),  # how the statute was found (ADR-0009)
    # Citations: normalised, and linked when the cited judgment is in the corpus.
    Column("reporter", Text),
    Column("citation", Text),
    Column("cited_judgment_id", BigInteger, ForeignKey("judgments.id", ondelete="SET NULL")),
    Column("surface", Text, nullable=False),
    Column("char_start", Integer, nullable=False),
    Column("char_end", Integer, nullable=False),
    CheckConstraint(
        "kind IN ('section', 'article', 'order_rule', 'citation')",
        name="ck_paragraph_references_kind",
    ),
    CheckConstraint(
        "resolution IS NULL OR resolution IN "
        "('named', 'defined', 'inherited', 'default', 'inferred', 'unresolved')",
        name="ck_paragraph_references_resolution",
    ),
    CheckConstraint(
        "(kind = 'citation') = (citation IS NOT NULL)", name="ck_paragraph_references_citation"
    ),
    Index("ix_paragraph_references_statute", "statute_id", "provision_base"),
    Index("ix_paragraph_references_paragraph", "paragraph_id"),
    Index("ix_paragraph_references_judgment", "judgment_id"),
    Index("ix_paragraph_references_citation", "citation"),
    Index("ix_paragraph_references_cited", "cited_judgment_id"),
)

# One row per language-model call: what it was for, tokens, cost and latency (#17,
# ADR-0003). Cache hits are rows too, with cached = true and no cost.
llm_calls = Table(
    "llm_calls",
    metadata,
    Column("id", BigInteger, Identity(), primary_key=True),
    Column("at", DateTime(timezone=True), nullable=False),
    Column("purpose", Text, nullable=False),
    Column("provider", Text, nullable=False),
    Column("model", Text, nullable=False),
    Column("input_tokens", Integer, nullable=False),
    Column("output_tokens", Integer, nullable=False),
    Column("cost_usd", Double, nullable=False),
    Column("latency_ms", Double, nullable=False),
    Column("cached", Boolean, nullable=False),
    Column("error", Text),
    Index("ix_llm_calls_at", "at"),
)
