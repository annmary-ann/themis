"""Create paragraphs and judgment_splits.

Revision ID: 0004
Revises: 0003
Create Date: 2026-11-19
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "judgment_splits",
        sa.Column(
            "judgment_id",
            sa.BigInteger,
            sa.ForeignKey("judgments.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("text_sha256", sa.Text, nullable=False),
        sa.Column("splitter_version", sa.Text, nullable=False),
        sa.Column("method", sa.Text, nullable=False),
        sa.Column("paragraph_count", sa.Integer, nullable=False),
        sa.Column("numbered_count", sa.Integer, nullable=False),
        sa.Column("max_number", sa.Integer, nullable=False),
        sa.Column("warnings", postgresql.JSONB, nullable=False, server_default="[]"),
        sa.Column("run_id", sa.BigInteger, sa.ForeignKey("ingest_runs.id"), nullable=False),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("method IN ('numbered', 'fallback')", name="ck_judgment_splits_method"),
    )
    op.create_table(
        "paragraphs",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column(
            "judgment_id",
            sa.BigInteger,
            sa.ForeignKey("judgments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("ordinal", sa.Integer, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("number", sa.Integer),
        sa.Column("label", sa.Text),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("page_start", sa.Integer, nullable=False),
        sa.Column("page_end", sa.Integer, nullable=False),
        sa.Column("char_start", sa.Integer, nullable=False),
        sa.Column("char_end", sa.Integer, nullable=False),
        sa.Column("content_hash", sa.Text, nullable=False),
        sa.UniqueConstraint("judgment_id", "ordinal", name="uq_paragraphs_judgment_ordinal"),
        sa.CheckConstraint(
            "kind IN ('preamble', 'numbered', 'unnumbered')", name="ck_paragraphs_kind"
        ),
    )
    op.create_index("ix_paragraphs_judgment_label", "paragraphs", ["judgment_id", "label"])


def downgrade() -> None:
    op.drop_table("paragraphs")
    op.drop_table("judgment_splits")
