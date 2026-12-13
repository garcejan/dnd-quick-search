"""Query classifications ("System 1" classifiers, PLAN.md §4.1 and §14) and human labels.

Additive: new tables only, query_log is unchanged. Deleting a query_log row (retention) cascades here.
The label list is copied, not imported, so this migration never changes when the code does: adding a label
in intent/schema.py needs a new migration that replaces the CHECK constraints.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-13
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

LABELS = (
    "spell",
    "class",
    "subclass",
    "lineage",
    "feat",
    "background",
    "item",
    "rules",
    "character_creation",
    "lore",
    "other",
    "out_of_scope",
)
_IN = ", ".join(f"'{label}'" for label in LABELS)


def upgrade() -> None:
    op.execute(
        f"""
        CREATE TABLE query_classifications (
          id                   bigserial PRIMARY KEY,
          query_id             uuid NOT NULL REFERENCES query_log(id) ON DELETE CASCADE,
          classifier           text NOT NULL,
          classifier_version   text NOT NULL,
          is_active            boolean NOT NULL,
          primary_category     text NOT NULL CHECK (primary_category IN ({_IN}, 'unknown')),
          secondary_categories text[] NOT NULL DEFAULT '{{}}',
          entities             text[] NOT NULL DEFAULT '{{}}',
          confidence           real,
          latency_ms           int,
          error                text,
          created_at           timestamptz NOT NULL DEFAULT now(),
          UNIQUE (query_id, classifier, classifier_version)
        )
        """
    )
    op.execute(
        "CREATE INDEX query_classifications_category_idx ON query_classifications (primary_category, created_at)"
    )
    op.execute(
        "CREATE INDEX query_classifications_classifier_idx ON query_classifications (classifier, classifier_version)"
    )
    op.execute(
        f"""
        CREATE TABLE query_labels (
          query_id             uuid PRIMARY KEY REFERENCES query_log(id) ON DELETE CASCADE,
          primary_category     text NOT NULL CHECK (primary_category IN ({_IN})),
          secondary_categories text[] NOT NULL DEFAULT '{{}}',
          labeled_by           text NOT NULL,
          labeled_at           timestamptz NOT NULL DEFAULT now()
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE query_labels")
    op.execute("DROP TABLE query_classifications")
