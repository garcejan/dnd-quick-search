"""Answering for the web API: answer cache, daily answer cap, query log, and streaming.

Flow for one question:
1. Cached answer for the same question + filters + k + model (younger than ANSWER_CACHE_TTL_DAYS)?
   Use it: no search, no LLM.
2. Otherwise search. If the daily LLM answer cap is reached, return the sources with a short note.
3. Otherwise the LLM writes the answer (streamed or not), which is cached.
4. Every question is written to query_log (no IP address), which feedback and the cap use.
"""

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from sqlalchemy import text

from dnd_search.config import Settings
from dnd_search.db.session import get_engine
from dnd_search.rag.chain import RagService, extract_citations
from dnd_search.rag.prompts import PROMPT_VERSION
from dnd_search.retrieval.hybrid import SearchFilters

log = logging.getLogger(__name__)

LIMIT_NOTE = (
    "Today's limit of written answers is used up, so here are the most relevant pages instead. "
    "Written answers are back tomorrow."
)
NO_SOURCES_NOTE = "I couldn't find anything about that in the D&D 5e wiki."


@dataclass
class Prepared:
    query_id: uuid.UUID
    docs: list[Document]
    cached_answer: str | None
    over_limit: bool
    started: float = field(default_factory=time.perf_counter)


def _cache_key(settings: Settings, question: str, filters: SearchFilters, k: int | None) -> str:
    normalized = re.sub(r"\s+", " ", question.strip().lower())
    payload = json.dumps(
        {
            "q": normalized,
            "cats": sorted(filters.categories or []),
            "ua": filters.include_ua,
            "hb": filters.include_homebrew,
            "k": k or settings.retrieval_k,
            "model": settings.chat_model,
            "prompt": PROMPT_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _doc_to_json(doc: Document) -> dict[str, Any]:
    return {"content": doc.page_content, "metadata": doc.metadata}


def source_list(docs: list[Document]) -> list[dict[str, Any]]:
    return [
        {
            "number": i,
            "title": d.metadata["title"],
            "url": d.metadata["url"],
            "heading_path": d.metadata.get("heading_path"),
            "category": d.metadata["category"],
            "score": d.metadata.get("score"),
        }
        for i, d in enumerate(docs, start=1)
    ]


class QAService:
    def __init__(self, settings: Settings, rag: RagService):
        self.settings = settings
        self.rag = rag

    def prepare(self, question: str, filters: SearchFilters, k: int | None, session_id: str) -> Prepared:
        query_id = uuid.uuid4()
        key = _cache_key(self.settings, question, filters, k)
        with get_engine().begin() as conn:
            row = conn.execute(
                text(
                    "SELECT answer, sources FROM answer_cache WHERE key = :key "
                    "AND created_at > now() - make_interval(days => :ttl)"
                ),
                {"key": key, "ttl": self.settings.answer_cache_ttl_days},
            ).first()
            if row:
                docs = [Document(page_content=d["content"], metadata=d["metadata"]) for d in row.sources]
                return Prepared(query_id, docs, row.answer, over_limit=False)
            used_today = conn.execute(
                text("SELECT count(*) FROM query_log WHERE llm_used AND ts >= date_trunc('day', now())")
            ).scalar_one()
        docs = self.rag.retrieve(question, filters, k, metadata={"session_id": session_id})
        return Prepared(query_id, docs, None, over_limit=used_today >= self.settings.daily_llm_answers)

    def finish(
        self,
        prep: Prepared,
        *,
        question: str,
        filters: SearchFilters,
        k: int | None,
        session_id: str,
        answer: str,
        llm_used: bool,
    ) -> list[int]:
        """Log the question (and cache a fresh answer). Returns the source numbers the answer cites."""
        cited = [c.number for c in extract_citations(answer, prep.docs)]
        retrieved = [{"url": d.metadata["url"], "category": d.metadata["category"]} for d in prep.docs]
        with get_engine().begin() as conn:
            conn.execute(
                text(
                    """INSERT INTO query_log (id, session_id, query, filters, retrieved, retrieved_categories,
                         answered, llm_used, cached, latency_ms)
                       VALUES (:id, :sid, :q, CAST(:filters AS jsonb), CAST(:retrieved AS jsonb), :cats,
                         :answered, :llm_used, :cached, :latency)"""
                ),
                {
                    "id": prep.query_id,
                    "sid": session_id,
                    "q": question,
                    "filters": json.dumps(
                        {
                            "categories": filters.categories,
                            "include_ua": filters.include_ua,
                            "include_homebrew": filters.include_homebrew,
                            "k": k,
                        }
                    ),
                    "retrieved": json.dumps(retrieved),
                    "cats": sorted({r["category"] for r in retrieved}),
                    "answered": bool(cited) or prep.cached_answer is not None,
                    "llm_used": llm_used,
                    "cached": prep.cached_answer is not None,
                    "latency": int((time.perf_counter() - prep.started) * 1000),
                },
            )
            if llm_used and answer.strip():
                conn.execute(
                    text(
                        """INSERT INTO answer_cache (key, answer, sources)
                           VALUES (:key, :answer, CAST(:sources AS jsonb))
                           ON CONFLICT (key) DO UPDATE SET answer = EXCLUDED.answer,
                             sources = EXCLUDED.sources, created_at = now()"""
                    ),
                    {
                        "key": _cache_key(self.settings, question, filters, k),
                        "answer": answer,
                        "sources": json.dumps([_doc_to_json(d) for d in prep.docs]),
                    },
                )
        return cited

    def ask(self, question: str, filters: SearchFilters, k: int | None, session_id: str) -> dict[str, Any]:
        prep = self.prepare(question, filters, k, session_id)
        llm_used = False
        if prep.cached_answer is not None:
            answer = prep.cached_answer
        elif not prep.docs:
            answer = NO_SOURCES_NOTE
        elif prep.over_limit:
            answer = LIMIT_NOTE
        else:
            answer = self.rag.generate(question, prep.docs, metadata={"session_id": session_id}).strip()
            llm_used = True
        cited = self.finish(
            prep, question=question, filters=filters, k=k, session_id=session_id, answer=answer, llm_used=llm_used
        )
        return {
            "query_id": str(prep.query_id),
            "answer": answer,
            "sources": source_list(prep.docs),
            "cited": cited,
            "cached": prep.cached_answer is not None,
            "limited": prep.over_limit,
            "latency_ms": int((time.perf_counter() - prep.started) * 1000),
        }

    def stream(self, question: str, filters: SearchFilters, k: int | None, session_id: str) -> Iterator[str]:
        """Server-Sent Events: `sources`, then `token`s, then `done` (or `error`)."""
        try:
            prep = self.prepare(question, filters, k, session_id)
        except Exception:
            log.exception("search failed")
            yield sse("error", {"message": "Search failed. Please try again."})
            return
        yield sse("sources", {"sources": source_list(prep.docs)})

        parts: list[str] = []
        llm_used = False
        try:
            if prep.cached_answer is not None:
                parts.append(prep.cached_answer)
                yield sse("token", {"text": prep.cached_answer})
            elif not prep.docs:
                parts.append(NO_SOURCES_NOTE)
                yield sse("token", {"text": NO_SOURCES_NOTE})
            elif prep.over_limit:
                parts.append(LIMIT_NOTE)
                yield sse("token", {"text": LIMIT_NOTE})
            else:
                llm_used = True
                for piece in self.rag.stream(question, prep.docs, metadata={"session_id": session_id}):
                    if piece:
                        parts.append(piece)
                        yield sse("token", {"text": piece})
        except Exception:
            log.exception("answer generation failed")
            yield sse("error", {"message": "The answer could not be written. Please try again."})
            llm_used = False  # don't cache a half answer
        answer = "".join(parts).strip()
        try:
            cited = self.finish(
                prep,
                question=question,
                filters=filters,
                k=k,
                session_id=session_id,
                answer=answer,
                llm_used=llm_used,
            )
        except Exception:
            log.exception("could not write the query log")
            cited = []
        yield sse(
            "done",
            {
                "query_id": str(prep.query_id),
                "cited": cited,
                "cached": prep.cached_answer is not None,
                "limited": prep.over_limit,
                "latency_ms": int((time.perf_counter() - prep.started) * 1000),
            },
        )

    def feedback(self, query_id: uuid.UUID, value: int, session_id: str) -> bool:
        """Store 👍 (1) / 👎 (-1). Only the session that asked can rate its own answer."""
        with get_engine().begin() as conn:
            result = conn.execute(
                text("UPDATE query_log SET feedback = :v WHERE id = :id AND session_id = :sid"),
                {"v": value, "id": query_id, "sid": session_id},
            )
        return bool(getattr(result, "rowcount", 0))


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
