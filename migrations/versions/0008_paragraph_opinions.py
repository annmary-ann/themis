"""Separate opinions: which opinion each paragraph belongs to.

A judgment can hold several opinions (a concurrence, a dissent, an "Order of the Court"),
each numbered from 1, so a paragraph label alone no longer identifies a paragraph within
a judgment. See ADR-0013.

Revision ID: 0008
Revises: 0007
Create Date: 2026-11-23
"""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "paragraphs", sa.Column("opinion", sa.SmallInteger, nullable=False, server_default="1")
    )
    op.add_column("paragraphs", sa.Column("opinion_label", sa.Text))
    op.create_check_constraint("ck_paragraphs_opinion", "paragraphs", "opinion >= 1")
    op.drop_index("ix_paragraphs_judgment_label", table_name="paragraphs")
    op.create_index(
        "ix_paragraphs_judgment_label", "paragraphs", ["judgment_id", "opinion", "label"]
    )
    op.add_column(
        "judgment_splits",
        sa.Column("opinion_count", sa.SmallInteger, nullable=False, server_default="1"),
    )


def downgrade() -> None:
    op.drop_column("judgment_splits", "opinion_count")
    op.drop_index("ix_paragraphs_judgment_label", table_name="paragraphs")
    op.create_index("ix_paragraphs_judgment_label", "paragraphs", ["judgment_id", "label"])
    op.drop_constraint("ck_paragraphs_opinion", "paragraphs", type_="check")
    op.drop_column("paragraphs", "opinion_label")
    op.drop_column("paragraphs", "opinion")
