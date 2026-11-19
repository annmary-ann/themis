"""Enable the Postgres extensions Themis relies on.

- vector: embeddings and nearest-neighbour search (pgvector)
- pg_trgm: trigram matching for fuzzy case-title lookup

Revision ID: 0001
Revises:
Create Date: 2026-11-19
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS pg_trgm")
    op.execute("DROP EXTENSION IF EXISTS vector")
