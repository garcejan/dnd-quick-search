"""Initial schema: raw pages, chunks with full-text and vector indexes, ingest runs.

Revision ID: 0001
Revises:
Create Date: 2026-12-03
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")
    op.execute(
        """
        CREATE TABLE raw_pages (
          url             text PRIMARY KEY,
          slug            text NOT NULL,
          category        text NOT NULL,
          title           text,
          html            text,
          markdown        text,
          meta            jsonb NOT NULL DEFAULT '{}',
          content_hash    text,
          indexed_hash    text,
          sitemap_lastmod timestamptz,
          fetched_at      timestamptz,
          last_seen_at    timestamptz,
          missing_runs    int NOT NULL DEFAULT 0,
          deleted_at      timestamptz,
          status          text
        )
        """
    )
    op.execute("CREATE INDEX raw_pages_category_idx ON raw_pages (category)")
    op.execute(
        """
        CREATE TABLE chunks (
          id           bigserial PRIMARY KEY,
          page_url     text NOT NULL REFERENCES raw_pages(url) ON DELETE CASCADE,
          ord          int NOT NULL,
          title        text NOT NULL,
          category     text NOT NULL,
          heading_path text,
          content      text NOT NULL,
          is_ua        boolean NOT NULL DEFAULT false,
          is_homebrew  boolean NOT NULL DEFAULT false,
          meta         jsonb NOT NULL DEFAULT '{}',
          tsv          tsvector GENERATED ALWAYS AS (
                         setweight(to_tsvector('english', coalesce(title, '')), 'A') ||
                         setweight(to_tsvector('english', coalesce(heading_path, '')), 'B') ||
                         setweight(to_tsvector('english', content), 'C')) STORED,
          embedding    vector(768),
          embed_model  text,
          content_hash text NOT NULL,
          UNIQUE (page_url, ord)
        )
        """
    )
    op.execute("CREATE INDEX chunks_tsv_idx ON chunks USING gin (tsv)")
    op.execute("CREATE INDEX chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX chunks_meta_idx ON chunks USING gin (meta jsonb_path_ops)")
    op.execute("CREATE INDEX chunks_category_idx ON chunks (category)")
    op.execute("CREATE INDEX chunks_title_trgm_idx ON chunks USING gin (lower(title) gin_trgm_ops)")
    op.execute(
        """
        CREATE TABLE ingest_runs (
          id          bigserial PRIMARY KEY,
          kind        text NOT NULL,
          started_at  timestamptz NOT NULL,
          finished_at timestamptz,
          stats       jsonb NOT NULL DEFAULT '{}',
          errors      jsonb NOT NULL DEFAULT '[]'
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS ingest_runs")
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS raw_pages")
