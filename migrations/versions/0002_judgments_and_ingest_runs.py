"""Create judgments and ingest run tracking tables.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-19
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ingest_runs",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("stage", sa.Text, nullable=False),
        sa.Column("status", sa.Text, nullable=False, server_default="running"),
        sa.Column("params", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("stats", postgresql.JSONB, nullable=False, server_default="{}"),
        sa.Column("error", sa.Text),
        sa.Column(
            "started_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "status IN ('running', 'succeeded', 'failed')", name="ck_ingest_runs_status"
        ),
    )
    op.create_table(
        "ingest_source_files",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("run_id", sa.BigInteger, sa.ForeignKey("ingest_runs.id"), nullable=False),
        sa.Column("key", sa.Text, nullable=False),
        sa.Column("etag", sa.Text),
        sa.Column("size_bytes", sa.BigInteger, nullable=False),
        sa.Column(
            "fetched_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_ingest_source_files_run_id", "ingest_source_files", ["run_id"])
    op.create_table(
        "judgments",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("source_path", sa.Text, nullable=False, unique=True),
        sa.Column("year", sa.SmallInteger, nullable=False),
        sa.Column("neutral_citation", sa.Text),
        sa.Column("report_citation", sa.Text),
        sa.Column("cnr", sa.Text),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("petitioner", sa.Text),
        sa.Column("respondent", sa.Text),
        sa.Column("bench", postgresql.ARRAY(sa.Text), nullable=False, server_default="{}"),
        sa.Column("decision_date", sa.Date),
        sa.Column("disposal_nature", sa.Text),
        sa.Column("languages", postgresql.ARRAY(sa.Text), nullable=False, server_default="{}"),
        sa.Column("headnote", sa.Text),
        sa.Column("source_scraped_at", sa.DateTime(timezone=True)),
        sa.Column("raw", postgresql.JSONB, nullable=False),
        sa.Column("record_hash", sa.Text, nullable=False),
        sa.Column("first_run_id", sa.BigInteger, sa.ForeignKey("ingest_runs.id"), nullable=False),
        sa.Column(
            "last_changed_run_id", sa.BigInteger, sa.ForeignKey("ingest_runs.id"), nullable=False
        ),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index("ix_judgments_year", "judgments", ["year"])
    op.create_index("ix_judgments_decision_date", "judgments", ["decision_date"])
    op.create_index("ix_judgments_neutral_citation", "judgments", ["neutral_citation"])


def downgrade() -> None:
    op.drop_table("judgments")
    op.drop_table("ingest_source_files")
    op.drop_table("ingest_runs")
