"""Parser tests against saved wiki pages (tests/fixtures/pages, CC BY-SA 3.0, dnd5e.wikidot.com)."""

from dnd_search.scraper.parse import parse_page
from dnd_search.taxonomy import classify_slug
from tests.conftest import fixture_html


def parse(slug: str):
    return parse_page(fixture_html(slug), slug, classify_slug(slug))


def test_spell_metadata():
    page = parse("spell:fireball")
    assert page.title == "Fireball"
    assert page.category == "spell"
    assert page.meta["level"] == 3
    assert page.meta["school"] == "evocation"
    assert page.meta["range"] == "150 feet"
    assert page.meta["concentration"] is False
    assert page.meta["classes"] == ["sorcerer", "wizard"]
    assert page.meta["source_book"] == "Player's Handbook"
    assert "8d6 fire damage" in page.markdown


def test_page_chrome_is_removed():
    page = parse("spell:fireball")
    for noise in ("nitroAds", "page-tags", "Report Ad"):
        assert noise not in page.markdown


def test_class_table_is_kept_as_markdown():
    page = parse("wizard")
    assert page.title == "Wizard"
    assert "| Level | Proficiency Bonus | Features |" in page.markdown
    assert "### Arcane Recovery" in page.markdown


def test_subclass_sources_line():
    page = parse("wizard:evocation")
    assert page.title == "Wizard: School of Evocation"
    assert page.meta["source_book"] == "Player's Handbook"


def test_tabs_become_headings():
    page = parse("spells:wizard")
    assert "### Cantrip" in page.markdown
    assert "### 9th Level" in page.markdown
    assert "| Acid Splash |" in page.markdown


def test_table_of_contents_removed_and_sections_kept():
    page = parse("lineage:elf")
    assert "Table of Contents" not in page.markdown
    assert "# Unearthed Arcana" in page.markdown


def test_item_metadata():
    page = parse("wondrous-items:bag-of-holding")
    assert page.meta["item_type"] == "wondrous item"
    assert page.meta["rarity"] == "uncommon"
    assert page.meta["attunement"] is False
