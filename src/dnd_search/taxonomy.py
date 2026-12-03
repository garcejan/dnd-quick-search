"""Page categories, derived from the wiki's URL slug.

One list of categories is shared by the scraper, the chunker, the retrieval filters and, later,
the query classifiers (PLAN.md §14), so labels cannot drift apart.
"""

from dataclasses import dataclass

CATEGORIES = (
    "spell",
    "class",
    "subclass",
    "lineage",
    "feat",
    "background",
    "item",
    "rules",
    "list",
    "other",
)

CORE_CLASSES = frozenset(
    [
        "artificer",
        "barbarian",
        "bard",
        "cleric",
        "druid",
        "fighter",
        "monk",
        "paladin",
        "ranger",
        "rogue",
        "sorcerer",
        "warlock",
        "wizard",
    ]
)
# Class-like roots that are not official, published classes.
HOMEBREW_CLASS_ROOTS = frozenset(
    {
        "blood-hunter",
        "7pack-bard",
        "7pack-sorcerer",
        "7pack-ranger",
        "7pack-warlock",
        "7pack-rogue",
        "7pack-barbarian",
        "7pack-wizard",
    }
)
UA_CLASS_ROOTS = frozenset({"mystic", "ranger-revised", "ranger-no-spells", "ranger-ambuscade-ua"})

ITEM_ROOTS = frozenset(
    {
        "armor",
        "weapons",
        "adventuring-gear",
        "tools",
        "firearms",
        "explosives",
        "poisons",
        "siege-equipment",
        "mounts-vehicles",
        "trinkets",
    }
)
LIST_ROOTS = frozenset({"spells", "lineage", "wondrous-items", "homebrew-spells", "artifact-properties"})
RULES_ROOTS = frozenset(
    {
        "madness",
        "epic-boons",
        "blessings",
        "charms",
        "sidekicks",
        "survivors",
        "currency",
        "spell-points",
        "this-is-your-life",
        "supernatural-gifts",
        "dark-gifts",
        "draconic-gifts",
        "quick-characters-ua",
        "sidekick",
    }
)
# Wikidot system pages, forums, drafts and site chrome: never indexed.
SKIP_PREFIXES = frozenset(
    {
        "admin",
        "admincss",
        "css",
        "deleted",
        "forum",
        "help",
        "home",
        "legal",
        "main",
        "nav",
        "search",
        "system",
        "wip",
        "redirect-hub",
    }
)


@dataclass(frozen=True)
class SlugInfo:
    category: str
    is_ua: bool
    is_homebrew: bool


def classify_slug(slug: str) -> SlugInfo | None:
    """Return the category for a page slug, or None if the page should not be indexed."""
    slug = slug.strip("/").lower()
    if not slug:
        return None
    prefix, sep, rest = slug.partition(":")
    if prefix in SKIP_PREFIXES:
        return None

    is_ua = slug.endswith("-ua") or "-ua-" in slug or prefix in UA_CLASS_ROOTS
    is_homebrew = prefix.startswith("homebrew") or prefix in HOMEBREW_CLASS_ROOTS

    if not sep:  # a root page such as /wizard or /armor
        if slug in CORE_CLASSES or slug in HOMEBREW_CLASS_ROOTS or slug in UA_CLASS_ROOTS:
            category = "class"
        elif slug in ITEM_ROOTS:
            category = "item"
        elif slug in LIST_ROOTS:
            category = "list"
        elif slug in RULES_ROOTS:
            category = "rules"
        else:
            category = "other"
        return SlugInfo(category, is_ua, is_homebrew or slug == "homebrew")

    match prefix:
        case "spell" | "homebrew-spell":
            category = "spell"
        case "spells":
            category = "list"
        case "lineage":
            category = "lineage"
        case "feat":
            category = "feat"
        case "background":
            category = "background"
        case "wondrous-items" | "poisons" | "siege-equipment":
            category = "item"
        case "discipline" | "disciplines":
            category, is_ua = "other", True  # Mystic psionic disciplines (Unearthed Arcana)
        case "multisubclass":
            category = "subclass"
        case "sidekick":
            category = "rules"
        case _ if prefix in CORE_CLASSES or prefix in HOMEBREW_CLASS_ROOTS or prefix in UA_CLASS_ROOTS:
            category = "class" if rest in {"infusions"} else "subclass"
        case _:
            category = "other"  # setting pages such as amonkhet:world, plane-shift
    return SlugInfo(category, is_ua, is_homebrew)
