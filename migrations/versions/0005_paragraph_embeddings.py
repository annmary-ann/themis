"""Create paragraph_embeddings, with an HNSW index for the default model.

Vectors are keyed by paragraph text (content hash) and model, not by paragraph id, so
re-splitting a judgment reuses vectors for unchanged paragraphs, and identical
paragraphs ("Leave granted.") are embedded once. See ADR-0008.

Revision ID: 0005
Revises: 0004
Create Date: 2026-11-20
"""

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "paragraph_embeddings",
        sa.Column("model", sa.Text, primary_key=True),
        sa.Column("content_hash", sa.Text, primary_key=True),
        sa.Column("window_index", sa.SmallInteger, primary_key=True),
        sa.Column("char_start", sa.Integer, nullable=False),
        sa.Column("char_end", sa.Integer, nullable=False),
        sa.Column("tokens", sa.Integer, nullable=False),
        sa.Column("embedding", Vector(), nullable=False),
        sa.Column("run_id", sa.BigInteger, sa.ForeignKey("ingest_runs.id"), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    # One HNSW index per model: the column holds vectors of any size, so each index
    # casts to its model's dimension and covers only that model's rows. Queries must use
    # the same cast and filter to be served by it (see themis.embedding.store).
    op.execute(
        "CREATE INDEX ix_paragraph_embeddings_hnsw_bge_small "
        "ON paragraph_embeddings USING hnsw ((embedding::vector(384)) vector_cosine_ops) "
        "WHERE model = 'BAAI/bge-small-en-v1.5'"
    )
    # Search hits come back as content hashes; this finds the paragraphs that hold them.
    op.create_index("ix_paragraphs_content_hash", "paragraphs", ["content_hash"])


def downgrade() -> None:
    op.drop_index("ix_paragraphs_content_hash", table_name="paragraphs")
    op.drop_table("paragraph_embeddings")
