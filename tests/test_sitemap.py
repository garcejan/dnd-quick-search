from datetime import UTC, datetime

from dnd_search.scraper.sitemap import normalize_url, page_sitemap_urls, parse_page_sitemap

BASE = "https://dnd5e.wikidot.com"


def test_page_sitemap_urls_skips_thread_and_category_sitemaps():
    index = (
        "http://dnd5e.wikidot.com/sitemap_page_1.xml http://dnd5e.wikidot.com/sitemap_thread_1.xml "
        "http://dnd5e.wikidot.com/sitemap_category_1.xml"
    )
    assert page_sitemap_urls(index, BASE) == ["http://dnd5e.wikidot.com/sitemap_page_1.xml"]


def test_parse_page_sitemap():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
<url><loc>https://dnd5e.wikidot.com/</loc></url>
<url><loc>http://dnd5e.wikidot.com/spell:fireball</loc><lastmod>2026-11-20T22:55:26+00:00</lastmod></url>
</urlset>"""
    entries = parse_page_sitemap(xml, BASE)
    assert [e.slug for e in entries] == ["", "spell:fireball"]
    assert entries[1].url == "https://dnd5e.wikidot.com/spell:fireball"
    assert entries[1].lastmod == datetime(2026, 11, 20, 22, 55, 26, tzinfo=UTC)
    assert entries[0].lastmod is None


def test_normalize_url():
    assert normalize_url("http://dnd5e.wikidot.com/wizard/", BASE) == "https://dnd5e.wikidot.com/wizard"
