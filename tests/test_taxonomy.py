import pytest

from dnd_search.taxonomy import classify_slug


@pytest.mark.parametrize(
    ("slug", "category", "is_ua", "is_homebrew"),
    [
        ("spell:fireball", "spell", False, False),
        ("homebrew-spell:decompose", "spell", False, True),
        ("wizard", "class", False, False),
        ("wizard:evocation", "subclass", False, False),
        ("artificer:archivist-ua", "subclass", True, False),
        ("artificer:infusions", "class", False, False),
        ("blood-hunter", "class", False, True),
        ("mystic", "class", True, False),
        ("lineage:elf", "lineage", False, False),
        ("lineage", "list", False, False),
        ("feat:sentinel", "feat", False, False),
        ("background:acolyte", "background", False, False),
        ("wondrous-items:bag-of-holding", "item", False, False),
        ("armor", "item", False, False),
        ("spells:wizard", "list", False, False),
        ("madness", "rules", False, False),
        ("discipline:adaptive-body", "other", True, False),
    ],
)
def test_classify_slug(slug, category, is_ua, is_homebrew):
    info = classify_slug(slug)
    assert info is not None
    assert (info.category, info.is_ua, info.is_homebrew) == (category, is_ua, is_homebrew)


@pytest.mark.parametrize("slug", ["", "forum:start", "system:page-tags", "nav:side", "help:_home", "main:about"])
def test_skipped_slugs(slug):
    assert classify_slug(slug) is None
