"""Word statistics for keyword search: in how many chunks each stemmed word appears.

Postgres ts_rank has no notion of how rare a word is, so "spell" counts as much as "fireball".
Search uses these counts to weight query words by rarity (BM25-style IDF). Refreshed after indexing.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-03
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE TABLE fts_lexemes (word text PRIMARY KEY, ndoc int NOT NULL)")
    op.execute("INSERT INTO fts_lexemes SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')")


def downgrade() -> None:
    op.execute("DROP TABLE fts_lexemes")
