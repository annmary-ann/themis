"""Full-text search over paragraphs: a generated tsvector column and a GIN index.

The vector is Postgres's English configuration (stemming, English stop words) minus
legal stop words: procedural filler so common in judgments that it only adds noise to
ranking ("court" is in 52% of paragraphs, "appellant" in 29%). They're removed with
ts_delete on stemmed lexemes, so no custom dictionary file is needed on the server.
See ADR-0010 and themis.retrieval.fulltext.LEGAL_STOP_WORDS (a test keeps them equal).

Revision ID: 0007
Revises: 0006
Create Date: 2026-11-22
"""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

# Stemmed forms of themis.retrieval.fulltext.LEGAL_STOP_WORDS, frozen for this revision.
LEGAL_STOP_LEXEMES = (
    "aforesaid", "also", "appel", "ble", "case", "counsel", "court", "dr", "herein",
    "hereinaft", "hon", "honbl", "howev", "judgment", "learn", "made", "may", "mr", "ms",
    "respond", "said", "shri", "smt", "sri", "supra", "therefor", "thereof", "upon",
    "v", "versus", "vs", "wherein", "would",
)  # fmt: skip


def upgrade() -> None:
    lexemes = ",".join(LEGAL_STOP_LEXEMES)
    op.execute(
        "ALTER TABLE paragraphs ADD COLUMN search_vector tsvector GENERATED ALWAYS AS "
        f"(ts_delete(to_tsvector('english'::regconfig, text), '{{{lexemes}}}'::text[])) STORED"
    )
    # Only the court's own paragraphs are searched; headnotes are never cited (ADR-0007).
    op.execute(
        "CREATE INDEX ix_paragraphs_search_vector ON paragraphs USING gin (search_vector) "
        "WHERE kind <> 'preamble'"
    )


def downgrade() -> None:
    op.execute("DROP INDEX ix_paragraphs_search_vector")
    op.execute("ALTER TABLE paragraphs DROP COLUMN search_vector")
