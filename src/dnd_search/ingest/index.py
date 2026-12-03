"""Build the search index: chunk changed pages, embed new chunks, write them to the chunks table.

Only pages whose content changed since the last run are re-chunked, and a chunk is only re-embedded
when its text or the embedding model changed, so a re-run with no changes makes no API calls.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime

from sqlalchemy import delete, or_, select, text, update

from dnd_search.config import Settings
from dnd_search.db.models import Chunk, IngestRun, RawPage
from dnd_search.db.session import session_scope
from dnd_search.ingest.chunk import ChunkDraft, chunk_page
from dnd_search.ingest.embed import Embedder, get_embedder

log = logging.getLogger(__name__)

PAGES_PER_BATCH = 25


@dataclass
class IndexStats:
    pages_indexed: int = 0
    pages_removed: int = 0
    chunks_written: int = 0
    chunks_embedded: int = 0
    chunks_reused: int = 0
    errors: list[dict[str, str]] = field(default_factory=list)


def _pages_to_index(settings: Settings, embed_model: str, force: bool) -> list[str]:
    with session_scope() as session:
        live = (RawPage.status == "ok") & RawPage.deleted_at.is_(None) & RawPage.markdown.is_not(None)
        if force:
            return list(session.scalars(select(RawPage.url).where(live)))
        stale_model = select(Chunk.page_url).where(
            or_(Chunk.embed_model.is_distinct_from(embed_model), Chunk.embedding.is_(None))
        )
        query = select(RawPage.url).where(
            live,
            or_(RawPage.indexed_hash.is_distinct_from(RawPage.content_hash), RawPage.url.in_(stale_model)),
        )
        return list(session.scalars(query))


def _remove_dead_pages() -> int:
    """Drop chunks of pages that were deleted, redirected or failed."""
    with session_scope() as session:
        dead = select(RawPage.url).where(or_(RawPage.status != "ok", RawPage.deleted_at.is_not(None)))
        result = session.execute(delete(Chunk).where(Chunk.page_url.in_(dead)))
        return getattr(result, "rowcount", 0) or 0


def _index_batch(urls: list[str], settings: Settings, embedder: Embedder, stats: IndexStats) -> None:
    with session_scope() as session:
        pages = list(session.scalars(select(RawPage).where(RawPage.url.in_(urls))))
        old_chunks = list(session.scalars(select(Chunk).where(Chunk.page_url.in_(urls))))
    reusable = {
        (c.page_url, c.content_hash): c.embedding
        for c in old_chunks
        if c.embed_model == embedder.model_name and c.embedding is not None
    }

    drafts: dict[str, list[ChunkDraft]] = {}
    for page in pages:
        drafts[page.url] = chunk_page(
            page.title or page.slug,
            page.category,
            page.markdown or "",
            page_is_ua=bool(page.meta.get("is_ua")),
            max_chars=settings.chunk_max_chars,
            whole_page_max_chars=settings.whole_page_max_chars,
        )

    to_embed = [(url, d) for url, ds in drafts.items() for d in ds if (url, d.content_hash) not in reusable]
    vectors: dict[tuple[str, str], list[float]] = {}
    if to_embed:
        titles = {p.url: p.title or p.slug for p in pages}
        embedded = embedder.embed_documents(
            [d.content for _, d in to_embed], titles=[titles[url] for url, _ in to_embed]
        )
        vectors = {(url, d.content_hash): v for (url, d), v in zip(to_embed, embedded, strict=True)}
        stats.chunks_embedded += len(to_embed)

    with session_scope() as session:
        for page in pages:
            session.execute(delete(Chunk).where(Chunk.page_url == page.url))
            for d in drafts[page.url]:
                key = (page.url, d.content_hash)
                vector = vectors.get(key) or reusable.get(key)
                if key in reusable and key not in vectors:
                    stats.chunks_reused += 1
                session.add(
                    Chunk(
                        page_url=page.url,
                        ord=d.ord,
                        title=page.title or page.slug,
                        category=page.category,
                        heading_path=d.heading_path,
                        content=d.content,
                        is_ua=d.is_ua,
                        is_homebrew=bool(page.meta.get("is_homebrew")),
                        meta={k: v for k, v in page.meta.items() if k not in {"is_ua", "is_homebrew"}},
                        embedding=vector,
                        embed_model=embedder.model_name,
                        content_hash=d.content_hash,
                    )
                )
                stats.chunks_written += 1
            session.execute(update(RawPage).where(RawPage.url == page.url).values(indexed_hash=page.content_hash))
            stats.pages_indexed += 1


def refresh_word_stats() -> None:
    """Recount in how many chunks each stemmed word appears (used to weight keyword search)."""
    with session_scope() as session:
        session.execute(text("DELETE FROM fts_lexemes"))
        session.execute(text("INSERT INTO fts_lexemes SELECT word, ndoc FROM ts_stat('SELECT tsv FROM chunks')"))


def build_index(settings: Settings, *, force: bool = False, embedder: Embedder | None = None) -> IndexStats:
    embedder = embedder or get_embedder(settings)
    stats = IndexStats()
    started = datetime.now(UTC)
    try:
        stats.pages_removed = _remove_dead_pages()
        urls = _pages_to_index(settings, embedder.model_name, force)
        log.info("%d pages to index with %s", len(urls), embedder.model_name)
        for i in range(0, len(urls), PAGES_PER_BATCH):
            batch = urls[i : i + PAGES_PER_BATCH]
            try:
                _index_batch(batch, settings, embedder, stats)
            except Exception as exc:  # keep going; the failed pages are retried on the next run
                log.exception("indexing batch failed")
                stats.errors.append({"urls": ", ".join(batch[:3]) + " …", "error": repr(exc)[:500]})
            log.info(
                "indexed %d/%d pages, %d chunks embedded",
                min(i + PAGES_PER_BATCH, len(urls)),
                len(urls),
                stats.chunks_embedded,
            )
        if stats.pages_indexed or stats.pages_removed:
            refresh_word_stats()
            with session_scope() as session:  # cached answers may cite changed pages
                session.execute(text("DELETE FROM answer_cache"))
    finally:
        with session_scope() as session:
            session.add(
                IngestRun(
                    kind="index",
                    started_at=started,
                    finished_at=datetime.now(UTC),
                    stats={k: v for k, v in vars(stats).items() if k != "errors"},
                    errors=stats.errors[:200],
                )
            )
    return stats
