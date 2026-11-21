"""Create paragraph_references and judgment_references.

One row per statute provision or case citation found in a paragraph. ("references" is a
reserved word in SQL, hence the prefix.) See ADR-0009.

Revision ID: 0006
Revises: 0005
Create Date: 2026-11-21
"""

import sqlalchemy as sa
from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "judgment_references",
        sa.Column(
            "judgment_id",
            sa.BigInteger,
            sa.ForeignKey("judgments.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("paragraphs_sha256", sa.Text, nullable=False),
        sa.Column("extractor_version", sa.Text, nullable=False),
        sa.Column("provision_count", sa.Integer, nullable=False),
        sa.Column("citation_count", sa.Integer, nullable=False),
        sa.Column("run_id", sa.BigInteger, sa.ForeignKey("ingest_runs.id"), nullable=False),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_table(
        "paragraph_references",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column(
            "paragraph_id",
            sa.BigInteger,
            sa.ForeignKey("paragraphs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "judgment_id",
            sa.BigInteger,
            sa.ForeignKey("judgments.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("statute_id", sa.Text),
        sa.Column("statute_name", sa.Text),
        sa.Column("provision", sa.Text),
        sa.Column("provision_base", sa.Text),
        sa.Column("resolution", sa.Text),
        sa.Column("reporter", sa.Text),
        sa.Column("citation", sa.Text),
        sa.Column(
            "cited_judgment_id",
            sa.BigInteger,
            sa.ForeignKey("judgments.id", ondelete="SET NULL"),
        ),
        sa.Column("surface", sa.Text, nullable=False),
        sa.Column("char_start", sa.Integer, nullable=False),
        sa.Column("char_end", sa.Integer, nullable=False),
        sa.CheckConstraint(
            "kind IN ('section', 'article', 'order_rule', 'citation')",
            name="ck_paragraph_references_kind",
        ),
        sa.CheckConstraint(
            "resolution IS NULL OR resolution IN "
            "('named', 'defined', 'inherited', 'default', 'inferred', 'unresolved')",
            name="ck_paragraph_references_resolution",
        ),
        sa.CheckConstraint(
            "(kind = 'citation') = (citation IS NOT NULL)",
            name="ck_paragraph_references_citation",
        ),
    )
    op.create_index(
        "ix_paragraph_references_statute",
        "paragraph_references",
        ["statute_id", "provision_base"],
    )
    op.create_index("ix_paragraph_references_paragraph", "paragraph_references", ["paragraph_id"])
    op.create_index("ix_paragraph_references_judgment", "paragraph_references", ["judgment_id"])
    op.create_index("ix_paragraph_references_citation", "paragraph_references", ["citation"])
    op.create_index("ix_paragraph_references_cited", "paragraph_references", ["cited_judgment_id"])


def downgrade() -> None:
    op.drop_table("paragraph_references")
    op.drop_table("judgment_references")
