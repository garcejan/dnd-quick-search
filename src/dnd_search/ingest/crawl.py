"""Mirror the wiki into the raw_pages table. Re-running only fetches pages whose sitemap lastmod changed."""

import hashlib
import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from dnd_search.config import Settings
from dnd_search.db.models import IngestRun, RawPage
from dnd_search.db.session import session_scope
from dnd_search.scraper.fetch import PoliteFetcher
from dnd_search.scraper.parse import ParseError, parse_page
from dnd_search.scraper.sitemap import SitemapEntry, page_sitemap_urls, parse_page_sitemap
from dnd_search.taxonomy import classify_slug

log = logging.getLogger(__name__)


@dataclass
class CrawlStats:
    seen: int = 0
    skipped_by_rule: int = 0
    fetched: int = 0
    changed: int = 0
    unchanged: int = 0
    redirects: int = 0
    errors: int = 0
    marked_deleted: int = 0
    error_list: list[dict[str, str]] = field(default_factory=list)


def content_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode()).hexdigest()


def read_sitemap(fetcher: PoliteFetcher, base_url: str) -> list[SitemapEntry]:
    index = fetcher.get(f"{base_url}/sitemap.xml")
    entries: list[SitemapEntry] = []
    for child in page_sitemap_urls(index.text, base_url):
        entries.extend(parse_page_sitemap(fetcher.get(child).text, base_url))
    return entries


def _needs_fetch(entry: SitemapEntry, existing: RawPage | None, full: bool) -> bool:
    if full or existing is None or existing.status in {"http_error", "parse_error"}:
        return True
    if entry.lastmod is None or existing.sitemap_lastmod is None:
        return True
    return entry.lastmod > existing.sitemap_lastmod


def _upsert(session: Session, values: dict) -> None:
    stmt = insert(RawPage).values(**values)
    update = {k: stmt.excluded[k] for k in values if k != "url"}
    session.execute(stmt.on_conflict_do_update(index_elements=["url"], set_=update))


def _fetch_one(
    fetcher: PoliteFetcher, entry: SitemapEntry, existing: RawPage | None, stats: CrawlStats, session: Session
) -> None:
    info = classify_slug(entry.slug)
    assert info is not None
    now = datetime.now(UTC)
    base = {
        "url": entry.url,
        "slug": entry.slug,
        "category": info.category,
        "last_seen_at": now,
        "missing_runs": 0,
        "deleted_at": None,
    }
    try:
        result = fetcher.get(entry.url)
    except Exception as exc:  # network failure after retries: keep whatever we had
        stats.errors += 1
        stats.error_list.append({"url": entry.url, "error": repr(exc)})
        _upsert(
            session,
            {**base, "status": "http_error"}
            if existing is None
            else {"url": entry.url, "slug": entry.slug, "category": info.category, "last_seen_at": now},
        )
        return
    stats.fetched += 1

    if result.is_redirect:
        stats.redirects += 1
        _upsert(
            session,
            {
                **base,
                "status": "redirect",
                "meta": {"redirect_to": result.location},
                "sitemap_lastmod": entry.lastmod,
                "fetched_at": now,
            },
        )
        return
    if result.status_code != 200:
        stats.errors += 1
        stats.error_list.append({"url": entry.url, "error": f"HTTP {result.status_code}"})
        # Never overwrite good content with an error page.
        values = {**base, "fetched_at": now}
        if existing is None or existing.markdown is None:
            values["status"] = "http_error"
        _upsert(session, values)
        return

    try:
        page = parse_page(result.text, entry.slug, info)
    except ParseError as exc:
        stats.errors += 1
        stats.error_list.append({"url": entry.url, "error": str(exc)})
        values = {**base, "fetched_at": now}
        if existing is None or existing.markdown is None:
            values["status"] = "parse_error"
        _upsert(session, values)
        return

    new_hash = content_hash(page.markdown)
    if existing is not None and existing.content_hash == new_hash:
        stats.unchanged += 1
    else:
        stats.changed += 1
    meta = {**page.meta, "is_ua": page.is_ua, "is_homebrew": page.is_homebrew}
    _upsert(
        session,
        {
            **base,
            "title": page.title,
            "html": page.content_html,
            "markdown": page.markdown,
            "meta": meta,
            "content_hash": new_hash,
            "sitemap_lastmod": entry.lastmod,
            "fetched_at": now,
            "status": "ok",
        },
    )


def crawl(
    settings: Settings, *, full: bool = False, limit: int | None = None, only_prefix: str | None = None
) -> CrawlStats:
    """Fetch new and changed pages. With `limit` or `only_prefix`, deletions are not tracked."""
    stats = CrawlStats()
    started = datetime.now(UTC)
    fetcher = PoliteFetcher(settings)
    base_url = settings.base_url.rstrip("/")
    try:
        entries = read_sitemap(fetcher, base_url)
        log.info("sitemap lists %d pages", len(entries))
        with session_scope() as session:
            existing = {p.url: p for p in session.scalars(select(RawPage))}
            session.expunge_all()

        partial = limit is not None or only_prefix is not None
        seen_urls: set[str] = set()
        for entry in entries:
            if only_prefix and not entry.slug.startswith(only_prefix):
                continue
            if classify_slug(entry.slug) is None:
                stats.skipped_by_rule += 1
                continue
            stats.seen += 1
            seen_urls.add(entry.url)
            current = existing.get(entry.url)
            if not _needs_fetch(entry, current, full):
                with session_scope() as session:
                    session.execute(
                        update(RawPage)
                        .where(RawPage.url == entry.url)
                        .values(last_seen_at=datetime.now(UTC), missing_runs=0, deleted_at=None)
                    )
                continue
            if limit is not None and stats.fetched >= limit:
                break
            with session_scope() as session:
                _fetch_one(fetcher, entry, current, stats, session)
            if stats.fetched and stats.fetched % 50 == 0:
                log.info("fetched %d pages (%d changed, %d errors)", stats.fetched, stats.changed, stats.errors)

        if not partial:
            with session_scope() as session:
                for url, page in existing.items():
                    if url in seen_urls or page.deleted_at is not None:
                        continue
                    missing = page.missing_runs + 1
                    values: dict = {"missing_runs": missing}
                    if missing >= settings.missing_runs_before_delete:
                        values["deleted_at"] = datetime.now(UTC)
                        stats.marked_deleted += 1
                    session.execute(update(RawPage).where(RawPage.url == url).values(**values))
    finally:
        fetcher.close()
        with session_scope() as session:
            session.add(
                IngestRun(
                    kind="crawl",
                    started_at=started,
                    finished_at=datetime.now(UTC),
                    stats={k: v for k, v in vars(stats).items() if k != "error_list"},
                    errors=stats.error_list[:200],
                )
            )
    return stats
