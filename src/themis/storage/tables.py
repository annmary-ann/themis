"""SQLAlchemy Core table definitions.

Alembic migrations are written by hand and must match these definitions; the
``test_schema_matches_migrations`` integration test checks that they do.
"""

from sqlalchemy import (
    ARRAY,
    BigInteger,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    MetaData,
    SmallInteger,
    Table,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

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
