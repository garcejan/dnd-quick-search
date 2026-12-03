"""Turn a wiki page's HTML into clean Markdown plus metadata."""

import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup, Tag
from markdownify import markdownify

from dnd_search.taxonomy import SlugInfo

# Elements inside #page-content that are not content.
NOISE_SELECTORS = [
    "#toc",
    "script",
    "style",
    "iframe",
    ".content-separator",
    ".wd-adunit",
    "[id^=wad-]",
    ".collapsible-block-folded",  # the "+ show" link of a collapsible block; the unfolded part stays
    ".collapsible-block-unfolded-link",
]


class ParseError(Exception):
    pass


@dataclass
class ParsedPage:
    title: str
    category: str
    markdown: str
    is_ua: bool
    is_homebrew: bool
    meta: dict[str, Any] = field(default_factory=dict)
    content_html: str = ""  # the raw #page-content element, kept so pages can be re-parsed offline


def _expand_tabs(soup: BeautifulSoup, content: Tag) -> None:
    """Wikidot tab views (yui-navset) hide all but one tab. Turn each tab into a heading + its content."""
    for navset in content.select("div.yui-navset"):
        names = [li.get_text(" ", strip=True) for li in navset.select("ul.yui-nav > li")]
        pane_box = navset.find("div", class_="yui-content")
        panes = pane_box.find_all("div", recursive=False) if isinstance(pane_box, Tag) else []
        wrapper = soup.new_tag("div")
        for i, pane in enumerate(panes):
            heading = soup.new_tag("h3")
            heading.string = names[i] if i < len(names) else f"Tab {i + 1}"
            wrapper.append(heading)
            wrapper.append(pane.extract())
        navset.replace_with(wrapper)


def _clean_markdown(md: str) -> str:
    md = md.replace("\xa0", " ")
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def _plain(line: str) -> str:
    """A Markdown line without emphasis markers, for metadata regexes."""
    return re.sub(r"[*_]+", "", line).strip()


SPELL_LEVEL_RE = re.compile(r"^(\d)(?:st|nd|rd|th)-level (\w+)(.*)$", re.I)
CANTRIP_RE = re.compile(r"^(\w+) cantrip(.*)$", re.I)
ITEM_LINE_RE = re.compile(r"^(wondrous item|armor|weapon|ring|rod|staff|wand|potion|scroll)\b[^,]*,\s*(.+)$", re.I)
RARITIES = ("very rare", "uncommon", "common", "rare", "legendary", "artifact", "varies")


def extract_meta(category: str, markdown: str) -> dict[str, Any]:
    lines = [_plain(line) for line in markdown.splitlines() if line.strip()]
    meta: dict[str, Any] = {}
    for line in lines[:6]:
        if m := re.match(r"^Sources?:\s*(.+)$", line):
            meta["source_book"] = m.group(1).strip()
            break

    if category == "spell":
        for line in lines[:6]:
            if m := SPELL_LEVEL_RE.match(line):
                meta["level"] = int(m.group(1))
                meta["school"] = m.group(2).lower()
                meta["ritual"] = "ritual" in m.group(3).lower()
                break
            if m := CANTRIP_RE.match(line):
                meta["level"] = 0
                meta["school"] = m.group(1).lower()
                meta["ritual"] = False
                break
        fields = {"Casting Time": "casting_time", "Range": "range", "Components": "components", "Duration": "duration"}
        for line in lines[:12]:
            for label, key in fields.items():
                if line.startswith(f"{label}:"):
                    meta[key] = line.split(":", 1)[1].strip()
        if "duration" in meta:
            meta["concentration"] = meta["duration"].lower().startswith("concentration")
        for line in lines:
            if line.startswith("Spell Lists."):
                names = line.removeprefix("Spell Lists.").split(",")
                meta["classes"] = [re.sub(r"\s*\(.*?\)", "", n).strip().lower() for n in names if n.strip()]
                break

    if category == "item":
        for line in lines[:4]:
            if m := ITEM_LINE_RE.match(line):
                meta["item_type"] = m.group(1).lower()
                rest = m.group(2).lower()
                meta["rarity"] = next((r for r in RARITIES if r in rest), None)
                meta["attunement"] = "requires attunement" in rest
                break
    return meta


def parse_page(html: str, slug: str, info: SlugInfo) -> ParsedPage:
    soup = BeautifulSoup(html, "html.parser")
    content = soup.select_one("#page-content")
    if content is None:
        raise ParseError(f"no #page-content in {slug}")

    title_el = soup.select_one("div.page-title") or soup.select_one("#page-title")
    if title_el:
        title = title_el.get_text(" ", strip=True)
    elif soup.title and soup.title.string:
        title = soup.title.string.split(" - DND 5th Edition")[0].strip()
    else:
        title = slug

    content_html = str(content)
    for selector in NOISE_SELECTORS:
        for el in content.select(selector):
            el.decompose()
    _expand_tabs(soup, content)

    markdown = _clean_markdown(markdownify(str(content), heading_style="ATX", bullets="-", strip=["a", "img"]))
    if not markdown:
        raise ParseError(f"empty content in {slug}")

    meta = extract_meta(info.category, markdown)
    source = meta.get("source_book", "")
    is_ua = info.is_ua or "unearthed arcana" in source.lower()
    is_homebrew = info.is_homebrew or "homebrew" in source.lower()
    return ParsedPage(
        title=title,
        category=info.category,
        markdown=markdown,
        is_ua=is_ua,
        is_homebrew=is_homebrew,
        meta=meta,
        content_html=content_html,
    )
