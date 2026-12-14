"""Daily usage of hosted inference that has a free allowance (the Cloudflare Workers AI neurons Clef uses).

One row per UTC day and provider: the app adds each call's tokens and estimated neurons, and stops calling
once the day's budget is used up or the provider says the free allocation is gone (`exhausted_at`). Days are
UTC because Cloudflare resets the allocation at 00:00 UTC.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-13
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE inference_usage (
          day           date NOT NULL,
          provider      text NOT NULL,
          calls         integer NOT NULL DEFAULT 0,
          input_tokens  bigint NOT NULL DEFAULT 0,
          neurons       double precision NOT NULL DEFAULT 0,
          skipped       integer NOT NULL DEFAULT 0,
          exhausted_at  timestamptz,
          PRIMARY KEY (day, provider)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE inference_usage")
