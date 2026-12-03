"""Hybrid search: Postgres full-text search + pgvector similarity, fused with Reciprocal Rank Fusion.

Each side returns its top `candidates` chunks; a chunk's score is the sum of w / (rrf_k + rank) over
the sides that found it, plus a small bonus when the query names the page title exactly.
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from sqlalchemy import text

from dnd_search.config import Settings
from dnd_search.db.session import get_engine
from dnd_search.ingest.embed import Embedder

log = logging.getLogger(__name__)

Mode = Literal["hybrid", "fts", "vector"]


@dataclass
class SearchFilters:
    categories: list[str] | None = None
    include_ua: bool = False
    include_homebrew: bool = False


@dataclass
class SearchHit:
    chunk_id: int
    page_url: str
    title: str
    category: str
    heading_path: str | None
    content: str
    score: float
    fts_rank: int | None
    vec_rank: int | None
    meta: dict[str, Any] = field(default_factory=dict)


def _filter_sql(filters: SearchFilters, params: dict[str, Any]) -> str:
    clauses = ["c.embedding IS NOT NULL"]
    if filters.categories:
        clauses.append("c.category = ANY(:categories)")
        params["categories"] = list(filters.categories)
    if not filters.include_ua:
        clauses.append("NOT c.is_ua")
    if not filters.include_homebrew:
        clauses.append("NOT c.is_homebrew")
    return " AND ".join(clauses)


def search(
    query: str,
    *,
    settings: Settings,
    embedder: Embedder | None = None,
    mode: Mode = "hybrid",
    k: int | None = None,
    filters: SearchFilters | None = None,
) -> list[SearchHit]:
    k = k or settings.retrieval_k
    filters = filters or SearchFilters()
    qvec: list[float] | None = None
    if mode in ("hybrid", "vector"):
        if embedder is None:
            raise ValueError("vector and hybrid search need an embedder")
        try:
            qvec = embedder.embed_query(query)
        except Exception:
            if mode == "vector":
                raise
            # Keep answering when the embedding API is down or out of quota: keyword search only.
            log.warning("query embedding failed; falling back to full-text search", exc_info=True)
            mode = "fts"
    params: dict[str, Any] = {
        "q": query,
        "qlower": query.lower(),
        "k": k,
        "candidates": max(settings.retrieval_candidates, k),
        "rrf_k": settings.rrf_k,
        "w_fts": settings.w_fts if mode != "vector" else 0.0,
        "w_vec": settings.w_vec if mode != "fts" else 0.0,
        "title_boost": settings.title_boost if mode == "hybrid" else 0.0,
    }
    where = _filter_sql(filters, params)

    ctes = []
    if mode in ("hybrid", "fts"):
        # Keyword side, BM25-style: each query word that a chunk contains scores its rarity (IDF, from
        # fts_lexemes), doubled when the word is in the page title. Plain ts_rank ignores rarity, so
        # "spell" or "damage" would outweigh "fireball". Words in half the chunks or more are dropped.
        ctes.append(f"""
        n AS (SELECT greatest(count(*), 1) AS total FROM chunks),
        qlex AS (
          SELECT ln((n.total - s.ndoc + 0.5) / (s.ndoc + 0.5)) AS idf,
                 quote_literal(l.word)::tsquery AS lq,
                 (quote_literal(l.word) || '\\:A')::tsquery AS lq_title,  -- \\: escapes the bind-param colon
                 l.word
          FROM unnest(tsvector_to_array(to_tsvector('english', :q))) AS l(word)
          JOIN fts_lexemes s ON s.word = l.word
          CROSS JOIN n
          WHERE s.ndoc < n.total * 0.5),
        tsq AS (SELECT string_agg(quote_literal(word), ' | ')::tsquery AS q FROM qlex),
        fts_scored AS (
          SELECT c.id,
                 (SELECT sum(x.idf * CASE WHEN c.tsv @@ x.lq_title THEN 2 WHEN c.tsv @@ x.lq THEN 1 ELSE 0 END)
                  FROM qlex x)
                 + 0.1 * ts_rank_cd(c.tsv, tsq.q, 1) AS s
          FROM chunks c, tsq
          WHERE tsq.q IS NOT NULL AND c.tsv @@ tsq.q AND {where}),
        fts AS (
          SELECT id, row_number() OVER (ORDER BY s DESC, id) AS r
          FROM fts_scored
          ORDER BY s DESC, id
          LIMIT :candidates)""")
    else:
        ctes.append("fts AS (SELECT NULL::bigint AS id, NULL::bigint AS r WHERE false)")
    if qvec is not None and mode in ("hybrid", "vector"):
        params["qvec"] = "[" + ",".join(f"{float(x):.8g}" for x in qvec) + "]"
        ctes.append(f"""
        vec AS (
          SELECT c.id, row_number() OVER (ORDER BY c.embedding <=> CAST(:qvec AS vector), c.id) AS r
          FROM chunks c
          WHERE {where}
          ORDER BY c.embedding <=> CAST(:qvec AS vector), c.id
          LIMIT :candidates)""")
    else:
        ctes.append("vec AS (SELECT NULL::bigint AS id, NULL::bigint AS r WHERE false)")

    sql = f"""
    WITH {",".join(ctes)}
    SELECT c.id, c.page_url, c.title, c.category, c.heading_path, c.content, c.meta,
           fts.r AS fts_rank, vec.r AS vec_rank,
           coalesce(:w_fts / (:rrf_k + fts.r), 0) + coalesce(:w_vec / (:rrf_k + vec.r), 0)
             + CASE WHEN length(c.title) >= 4 AND position(lower(c.title) IN :qlower) > 0
                    THEN :title_boost ELSE 0 END AS score
    FROM chunks c
    LEFT JOIN fts ON fts.id = c.id
    LEFT JOIN vec ON vec.id = c.id
    WHERE fts.id IS NOT NULL OR vec.id IS NOT NULL
    ORDER BY score DESC, c.id
    LIMIT :k
    """
    with get_engine().begin() as conn:
        # Filtered HNSW scans keep looking until enough rows pass the filter (pgvector >= 0.8).
        conn.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
        conn.execute(text("SET LOCAL hnsw.ef_search = 100"))
        rows = conn.execute(text(sql), params).mappings().all()
    return [
        SearchHit(
            chunk_id=r["id"],
            page_url=r["page_url"],
            title=r["title"],
            category=r["category"],
            heading_path=r["heading_path"],
            content=r["content"],
            score=float(r["score"]),
            fts_rank=r["fts_rank"],
            vec_rank=r["vec_rank"],
            meta=r["meta"] or {},
        )
        for r in rows
    ]


def hit_to_document(hit: SearchHit) -> Document:
    return Document(
        page_content=hit.content,
        metadata={
            "chunk_id": hit.chunk_id,
            "url": hit.page_url,
            "title": hit.title,
            "category": hit.category,
            "heading_path": hit.heading_path,
            "score": hit.score,
            "fts_rank": hit.fts_rank,
            "vec_rank": hit.vec_rank,
            "source_book": hit.meta.get("source_book"),
        },
    )


class HybridRetriever(BaseRetriever):
    """LangChain retriever over `search()`, so it plugs into LCEL chains and Langfuse callbacks."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    settings: Settings
    embedder: Any = None  # an Embedder (a Protocol, which pydantic can't validate)
    mode: Mode = "hybrid"
    k: int | None = None
    filters: SearchFilters | None = None

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        hits = search(
            query,
            settings=self.settings,
            embedder=self.embedder,
            mode=self.mode,
            k=self.k,
            filters=self.filters,
        )
        return [hit_to_document(h) for h in hits]
