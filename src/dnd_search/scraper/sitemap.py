"""Read the wiki's sitemap: the list of page URLs with their last-modified time."""

import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit
from xml.etree import ElementTree

NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}


@dataclass(frozen=True)
class SitemapEntry:
    url: str
    slug: str
    lastmod: datetime | None


def page_sitemap_urls(index_text: str, base_url: str) -> list[str]:
    """Child sitemaps that list pages. Wikidot serves the index as plain space-separated URLs
    (not XML), and also lists forum-thread and category sitemaps, which we skip."""
    host = re.escape(urlsplit(base_url).netloc)
    found = re.findall(rf"https?://{host}/sitemap_page_\d+\.xml", index_text)
    return sorted(set(found), key=found.index)


def normalize_url(url: str, base_url: str) -> str:
    """Use one canonical form (https, the base host, no trailing slash) as the primary key."""
    path = urlsplit(url).path.strip("/")
    return f"{base_url.rstrip('/')}/{path}"


def slug_of(url: str) -> str:
    return urlsplit(url).path.strip("/")


def parse_page_sitemap(xml_text: str, base_url: str) -> list[SitemapEntry]:
    root = ElementTree.fromstring(xml_text.encode())
    entries: list[SitemapEntry] = []
    for node in root.findall("sm:url", NS):
        loc = node.findtext("sm:loc", default="", namespaces=NS).strip()
        if not loc:
            continue
        lastmod_text = node.findtext("sm:lastmod", default="", namespaces=NS).strip()
        lastmod = datetime.fromisoformat(lastmod_text) if lastmod_text else None
        url = normalize_url(loc, base_url)
        entries.append(SitemapEntry(url=url, slug=slug_of(url), lastmod=lastmod))
    return entries
