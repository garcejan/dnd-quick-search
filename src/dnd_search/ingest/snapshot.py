"""Export the mirrored pages to a gzipped JSONL file, and import them back.

The snapshot lets a fresh database be filled with no network access (for example when the wiki is down).
Content is from dnd5e.wikidot.com under CC BY-SA 3.0.
"""

import gzip
import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from dnd_search.db.models import RawPage
from dnd_search.db.session import session_scope

FIELDS = (
    "url",
    "slug",
    "category",
    "title",
    "html",
    "markdown",
    "meta",
    "content_hash",
    "sitemap_lastmod",
    "fetched_at",
    "status",
)
DATE_FIELDS = ("sitemap_lastmod", "fetched_at")


def export_snapshot(path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with session_scope() as session, gzip.open(path, "wt", encoding="utf-8") as out:
        pages = session.scalars(
            select(RawPage).where(RawPage.status == "ok", RawPage.deleted_at.is_(None)).order_by(RawPage.url)
        )
        for page in pages:
            row = {f: getattr(page, f) for f in FIELDS}
            for f in DATE_FIELDS:
                row[f] = row[f].isoformat() if row[f] else None
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def import_snapshot(path: Path) -> int:
    count = 0
    with gzip.open(path, "rt", encoding="utf-8") as src, session_scope() as session:
        for line in src:
            row = json.loads(line)
            for f in DATE_FIELDS:
                row[f] = datetime.fromisoformat(row[f]) if row.get(f) else None
            values = {f: row.get(f) for f in FIELDS}
            stmt = insert(RawPage).values(**values, missing_runs=0)
            session.execute(
                stmt.on_conflict_do_update(
                    index_elements=["url"], set_={f: stmt.excluded[f] for f in FIELDS if f != "url"}
                )
            )
            count += 1
    return count
