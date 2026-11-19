"""Create judgment_texts for extracted PDF text.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-19
"""

import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "judgment_texts",
        sa.Column(
            "judgment_id",
            sa.BigInteger,
            sa.ForeignKey("judgments.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("status", sa.Text, nullable=False),
        sa.Column("page_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("char_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("text", sa.Text),
        sa.Column("pdf_sha256", sa.Text, nullable=False),
        sa.Column("pdf_bytes", sa.BigInteger, nullable=False),
        sa.Column("extractor", sa.Text, nullable=False),
        sa.Column("error", sa.Text),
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
        sa.CheckConstraint("status IN ('ok', 'empty', 'error')", name="ck_judgment_texts_status"),
    )
    op.create_index("ix_judgment_texts_status", "judgment_texts", ["status"])


def downgrade() -> None:
    op.drop_table("judgment_texts")
