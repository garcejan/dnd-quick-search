from dnd_search.ingest.chunk import chunk_page
from dnd_search.scraper.parse import parse_page
from dnd_search.taxonomy import classify_slug
from tests.conftest import fixture_html


def chunks_for(slug: str, **kw):
    page = parse_page(fixture_html(slug), slug, classify_slug(slug))
    return chunk_page(page.title, page.category, page.markdown, page_is_ua=page.is_ua, **kw)


def test_short_spell_is_one_chunk():
    chunks = chunks_for("spell:fireball")
    assert len(chunks) == 1
    assert chunks[0].content.startswith("Fireball\n\n")


def test_class_page_is_split_by_heading_with_context_line():
    chunks = chunks_for("wizard")
    paths = [c.heading_path for c in chunks]
    assert "Class Features > Arcane Recovery" in paths
    arcane = next(c for c in chunks if c.heading_path == "Class Features > Arcane Recovery")
    assert arcane.content.startswith("Wizard — Class Features > Arcane Recovery\n\n")
    assert all(len(c.content) < 1500 + 200 for c in chunks)


def test_tables_are_not_cut_mid_row_and_repeat_header():
    chunks = chunks_for("spells:wizard", max_chars=800)
    table_chunks = [c for c in chunks if "| Spell Name |" in c.content]
    assert len(table_chunks) > 5
    for c in table_chunks:
        for line in c.content.splitlines():
            if line.startswith("|"):
                assert line.rstrip().endswith("|")


def test_unearthed_arcana_sections_are_flagged():
    chunks = chunks_for("lineage:elf")
    ua = [c for c in chunks if c.is_ua]
    assert ua
    assert all("Unearthed Arcana" in (c.heading_path or "") for c in ua)
    assert not any(c.is_ua for c in chunks if "Player's Handbook" in (c.heading_path or ""))


def test_chunk_hashes_are_stable():
    assert [c.content_hash for c in chunks_for("wizard")] == [c.content_hash for c in chunks_for("wizard")]
