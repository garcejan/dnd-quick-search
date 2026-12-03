"""Split a page's Markdown into chunks for search.

- Short pages (a spell, feat, background or item) stay whole: splitting them hurts recall.
- Longer pages are split by heading; each chunk knows its heading path ("Wizard > Arcane Recovery").
- Tables are never cut in the middle of a row; a table too large for one chunk is split by rows,
  repeating its header in each part.
- Every chunk starts with a context line (title and heading path), which helps both full-text and
  vector search on short sections.
"""

import hashlib
import re
from dataclasses import dataclass

WHOLE_PAGE_CATEGORIES = frozenset({"spell", "feat", "background", "item"})
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


@dataclass
class ChunkDraft:
    ord: int
    heading_path: str | None
    content: str
    is_ua: bool
    content_hash: str


@dataclass
class _Section:
    path: list[str]
    lines: list[str]


def _sections(markdown: str) -> list[_Section]:
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(path=[], lines=[])
    for line in markdown.splitlines():
        m = HEADING_RE.match(line)
        if m and not line.startswith("|"):
            if any(s.strip() for s in current.lines):
                sections.append(current)
            level, name = len(m.group(1)), re.sub(r"[*_]+", "", m.group(2)).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, name))
            current = _Section(path=[n for _, n in stack], lines=[])
        else:
            current.lines.append(line)
    if any(s.strip() for s in current.lines):
        sections.append(current)
    return sections


def _blocks(lines: list[str]) -> list[str]:
    """Paragraph-like blocks: separated by blank lines; a run of table rows is one block."""
    blocks: list[str] = []
    buf: list[str] = []
    in_table = False
    for line in lines:
        is_row = line.lstrip().startswith("|")
        if not line.strip() or (buf and is_row != in_table):
            if buf:
                blocks.append("\n".join(buf))
            buf = []
            if not line.strip():
                in_table = False
                continue
        buf.append(line)
        in_table = is_row
    if buf:
        blocks.append("\n".join(buf))
    return blocks


def _split_big_block(block: str, max_chars: int) -> list[str]:
    lines = block.splitlines()
    if lines and lines[0].lstrip().startswith("|"):
        header = lines[:2] if len(lines) > 1 and set(lines[1].replace("|", "").strip()) <= set("-: ") else lines[:1]
        rows = lines[len(header) :]
        parts, buf = [], list(header)
        for row in rows:
            if len("\n".join(buf + [row])) > max_chars and len(buf) > len(header):
                parts.append("\n".join(buf))
                buf = list(header)
            buf.append(row)
        parts.append("\n".join(buf))
        return parts
    # Plain text: split on sentence ends, then hard-cut anything still too long.
    pieces = re.split(r"(?<=[.!?])\s+", block)
    parts, buf_text = [], ""
    for piece in pieces:
        candidate = f"{buf_text} {piece}".strip()
        if len(candidate) > max_chars and buf_text:
            parts.append(buf_text)
            buf_text = piece
        else:
            buf_text = candidate
    if buf_text:
        parts.append(buf_text)
    return [p[i : i + max_chars] for p in parts for i in range(0, len(p), max_chars)]


def _pack(blocks: list[str], max_chars: int) -> list[str]:
    chunks: list[str] = []
    buf: list[str] = []
    for block in blocks:
        for piece in _split_big_block(block, max_chars) if len(block) > max_chars else [block]:
            if buf and len("\n\n".join(buf + [piece])) > max_chars:
                chunks.append("\n\n".join(buf))
                buf = []
            buf.append(piece)
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def chunk_page(
    title: str,
    category: str,
    markdown: str,
    *,
    page_is_ua: bool = False,
    max_chars: int = 1500,
    whole_page_max_chars: int = 4000,
) -> list[ChunkDraft]:
    markdown = markdown.strip()
    if not markdown:
        return []
    if category in WHOLE_PAGE_CATEGORIES and len(markdown) <= whole_page_max_chars:
        content = f"{title}\n\n{markdown}"
        return [ChunkDraft(0, None, content, page_is_ua, _hash(content))]

    drafts: list[ChunkDraft] = []
    for section in _sections(markdown):
        heading_path = " > ".join(section.path) or None
        is_ua = page_is_ua or "unearthed arcana" in (heading_path or "").lower()
        header = f"{title} — {heading_path}" if heading_path else title
        for body in _pack(_blocks(section.lines), max_chars):
            content = f"{header}\n\n{body}"
            drafts.append(ChunkDraft(len(drafts), heading_path, content, is_ua, _hash(content)))
    return drafts
