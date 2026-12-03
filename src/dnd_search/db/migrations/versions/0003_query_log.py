"""Query log (one row per question, for feedback, the daily answer cap and later the query
classifiers in PLAN.md §14) and the answer cache.

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-03
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE query_log (
          id                   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
          ts                   timestamptz NOT NULL DEFAULT now(),
          session_id           text,
          query                text NOT NULL,
          filters              jsonb,
          trace_id             text,
          retrieved            jsonb,
          retrieved_categories text[],
          answered             boolean NOT NULL DEFAULT false,
          llm_used             boolean NOT NULL DEFAULT false,
          cached               boolean NOT NULL DEFAULT false,
          latency_ms           int,
          feedback             smallint CHECK (feedback IN (-1, 1))
        )
        """
    )
    op.execute("CREATE INDEX query_log_ts_idx ON query_log (ts)")
    op.execute(
        """
        CREATE TABLE answer_cache (
          key         text PRIMARY KEY,
          answer      text NOT NULL,
          sources     jsonb NOT NULL,
          created_at  timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE answer_cache")
    op.execute("DROP TABLE query_log")
