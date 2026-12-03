"""End-to-end ingest and search against a real Postgres (the dnd_test database), fully offline:
the wiki is served from saved fixture pages and embeddings are fake."""

from datetime import UTC, datetime

import pytest
from sqlalchemy import select, text

from dnd_search.db.models import RawPage
from dnd_search.db.session import get_engine, session_scope
from dnd_search.ingest import crawl as crawl_module
from dnd_search.ingest.crawl import crawl
from dnd_search.ingest.embed import get_embedder
from dnd_search.ingest.index import build_index
from dnd_search.ingest.snapshot import export_snapshot, import_snapshot
from dnd_search.retrieval.hybrid import SearchFilters, search
from dnd_search.scraper.fetch import FetchResult
from tests.conftest import fixture_html

pytestmark = pytest.mark.db

BASE = "https://dnd5e.wikidot.com"
SLUGS = [
    "spell:fireball",
    "wizard",
    "wizard:evocation",
    "lineage:elf",
    "feat:sentinel",
    "background:acolyte",
    "wondrous-items:bag-of-holding",
    "armor",
    "spells:wizard",
]
LASTMOD = "2026-11-01T00:00:00+00:00"


class FakeFetcher:
    """Serves the sitemap and fixture pages instead of the real wiki."""

    calls: list[str] = []

    def __init__(self, settings, lastmod: str = LASTMOD, extra: dict[str, str] | None = None):
        self.lastmod = FakeFetcher.lastmod_override or lastmod
        self.extra = extra or {}

    lastmod_override: str | None = None

    def get(self, url: str) -> FetchResult:
        FakeFetcher.calls.append(url)
        if url.endswith("/sitemap.xml"):
            return FetchResult(url, 200, f"{BASE}/sitemap_page_1.xml {BASE}/sitemap_thread_1.xml")
        if url.endswith("/sitemap_page_1.xml"):
            locs = "".join(
                f"<url><loc>{BASE}/{s}</loc><lastmod>{self.lastmod}</lastmod></url>"
                for s in [*SLUGS, "forum:start", "tiefling"]
            )
            return FetchResult(url, 200, f'<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{locs}</urlset>')
        slug = url.removeprefix(f"{BASE}/")
        if slug == "tiefling":
            return FetchResult(url, 301, "", location=f"{BASE}/lineage:tiefling")
        return FetchResult(url, 200, fixture_html(slug))

    def close(self) -> None:
        pass


@pytest.fixture
def ingested(settings, monkeypatch):
    FakeFetcher.calls = []
    FakeFetcher.lastmod_override = None
    monkeypatch.setattr(crawl_module, "PoliteFetcher", FakeFetcher)
    crawl_stats = crawl(settings)
    index_stats = build_index(settings)
    return settings, crawl_stats, index_stats


def test_crawl_and_index(ingested):
    settings, crawl_stats, index_stats = ingested
    assert crawl_stats.seen == len(SLUGS) + 1  # + the redirect; forum page skipped by rule
    assert crawl_stats.skipped_by_rule == 1
    assert crawl_stats.redirects == 1
    assert crawl_stats.errors == 0
    assert index_stats.pages_indexed == len(SLUGS)
    assert index_stats.chunks_embedded == index_stats.chunks_written > len(SLUGS)
    with session_scope() as s:
        redirect = s.get(RawPage, f"{BASE}/tiefling")
        assert redirect.status == "redirect"


def test_rerun_fetches_and_embeds_nothing_when_unchanged(ingested, monkeypatch):
    settings, _, _ = ingested
    FakeFetcher.calls = []
    again = crawl(settings)
    assert again.fetched == 0
    assert all("sitemap" in c for c in FakeFetcher.calls)
    assert build_index(settings).chunks_embedded == 0


def test_changed_lastmod_refetches_but_reuses_embeddings(ingested):
    settings, _, _ = ingested
    FakeFetcher.lastmod_override = "2026-12-01T00:00:00+00:00"
    again = crawl(settings)
    assert again.fetched == len(SLUGS) + 1
    assert again.unchanged == len(SLUGS)
    assert build_index(settings).chunks_embedded == 0


def test_pages_missing_from_sitemap_are_deleted_after_two_runs(ingested):
    settings, _, _ = ingested
    with session_scope() as s:
        s.add(
            RawPage(
                url=f"{BASE}/feat:gone",
                slug="feat:gone",
                category="feat",
                status="ok",
                markdown="Gone",
                content_hash="x",
                last_seen_at=datetime.now(UTC),
            )
        )
    crawl(settings)
    with session_scope() as s:
        assert s.get(RawPage, f"{BASE}/feat:gone").deleted_at is None
    crawl(settings)
    with session_scope() as s:
        assert s.get(RawPage, f"{BASE}/feat:gone").deleted_at is not None


def test_full_text_search_finds_exact_names(ingested):
    settings, _, _ = ingested
    hits = search("fireball", settings=settings, mode="fts", k=3)
    assert hits[0].page_url == f"{BASE}/spell:fireball"
    hits = search("How does Arcane Recovery work for a wizard?", settings=settings, mode="fts", k=3)
    assert hits[0].heading_path == "Class Features > Arcane Recovery"


def test_hybrid_search_runs_and_ranks_exact_match_first(ingested):
    settings, _, _ = ingested
    hits = search("Fireball damage", settings=settings, embedder=get_embedder(settings), k=5)
    assert hits[0].page_url == f"{BASE}/spell:fireball"
    assert hits[0].fts_rank == 1


def test_filters(ingested):
    # Keyword mode, because fake embeddings make the vector side random. Filters are the same SQL in both.
    settings, _, _ = ingested
    hits = search("Avariel elf flight", settings=settings, mode="fts", k=10)
    assert not any("Unearthed Arcana" in (h.heading_path or "") for h in hits)
    hits = search("Avariel elf flight", settings=settings, mode="fts", k=10, filters=SearchFilters(include_ua=True))
    assert hits[0].heading_path == "Unearthed Arcana > Avariel Elf"
    hits = search(
        "elf", settings=settings, embedder=get_embedder(settings), k=10, filters=SearchFilters(categories=["spell"])
    )
    assert {h.category for h in hits} <= {"spell"}


def test_snapshot_round_trip(ingested, tmp_path):
    settings, _, _ = ingested
    path = tmp_path / "pages.jsonl.gz"
    assert export_snapshot(path) == len(SLUGS)
    with get_engine().begin() as conn:
        conn.execute(text("TRUNCATE chunks, raw_pages CASCADE"))
    assert import_snapshot(path) == len(SLUGS)
    assert build_index(settings).pages_indexed == len(SLUGS)
    with session_scope() as s:
        titles = set(s.scalars(select(RawPage.title)))
    assert "Fireball" in titles


def test_hybrid_falls_back_to_full_text_when_embedding_fails(ingested):
    settings, _, _ = ingested

    class BrokenEmbedder:
        model_name = "broken"

        def embed_query(self, text):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    hits = search("fireball", settings=settings, embedder=BrokenEmbedder(), k=3)
    assert hits[0].page_url == f"{BASE}/spell:fireball"
    assert all(h.vec_rank is None for h in hits)
    with pytest.raises(RuntimeError):
        search("fireball", settings=settings, embedder=BrokenEmbedder(), mode="vector")
