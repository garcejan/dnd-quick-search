"""Answering for the web API: answer cache, daily answer cap, query log, and streaming.

Flow for one question:
1. Cached answer for the same question + filters + k + model (younger than ANSWER_CACHE_TTL_DAYS)?
   Use it: no search, no LLM.
2. Otherwise search. If the daily LLM answer cap is reached, return the sources with a short note.
3. Otherwise the LLM writes the answer (streamed or not), which is cached.
4. Every question is written to query_log (no IP address), which feedback and the cap use.
5. With Langfuse keys set, each question is one trace whose id is the query_log id (observability.AskTrace).
6. The query classifiers (intent/) start with the question, next to the search, and their labels are saved to
   query_classifications once the query_log row exists. They never delay or change the answer.
"""

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from sqlalchemy import text

from dnd_search.config import Settings
from dnd_search.db.session import get_engine
from dnd_search.intent.registry import IntentRunner
from dnd_search.intent.schema import ClassifierResult
from dnd_search.observability import AskTrace, score_feedback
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
    trace: AskTrace
    intents: list[Future[ClassifierResult]] = field(default_factory=list)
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


def _filters_json(filters: SearchFilters, k: int | None) -> dict[str, Any]:
    return {
        "categories": filters.categories,
        "include_ua": filters.include_ua,
        "include_homebrew": filters.include_homebrew,
        "k": k,
    }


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
    def __init__(self, settings: Settings, rag: RagService, intents: IntentRunner | None = None):
        self.settings = settings
        self.rag = rag
        self.intents = intents

    def prepare(self, question: str, filters: SearchFilters, k: int | None, session_id: str) -> Prepared:
        query_id = uuid.uuid4()
        trace = AskTrace(
            query_id,
            question=question,
            session_id=session_id,
            filters=_filters_json(filters, k),
            version=PROMPT_VERSION,
        )
        intents = self.intents.start(question, trace) if self.intents else []
        try:
            prep = self._prepare(query_id, trace, question, filters, k)
            prep.intents = intents
            return prep
        except Exception as exc:
            trace.end(error=f"search failed: {type(exc).__name__}")
            trace.close_intents()
            raise

    def _prepare(
        self, query_id: uuid.UUID, trace: AskTrace, question: str, filters: SearchFilters, k: int | None
    ) -> Prepared:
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
                return Prepared(query_id, docs, row.answer, over_limit=False, trace=trace)
            used_today = conn.execute(
                text("SELECT count(*) FROM query_log WHERE llm_used AND ts >= date_trunc('day', now())")
            ).scalar_one()
        docs = self.rag.retrieve(question, filters, k, trace=trace)
        return Prepared(query_id, docs, None, over_limit=used_today >= self.settings.daily_llm_answers, trace=trace)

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
        error: str | None = None,
    ) -> list[int]:
        """Log the question (and cache a fresh answer), and close its trace. Returns the cited source numbers."""
        cited = [c.number for c in extract_citations(answer, prep.docs)]
        logged = False
        try:
            self._log(
                prep,
                question=question,
                filters=filters,
                k=k,
                session_id=session_id,
                answer=answer,
                llm_used=llm_used,
                cited=cited,
            )
            logged = True
        finally:
            prep.trace.end(
                output={"answer": answer},
                metadata={
                    "cached": prep.cached_answer is not None,
                    "limited": prep.over_limit,
                    "llm_used": llm_used,
                    "cited": cited,
                    "sources": len(prep.docs),
                    "latency_ms": int((time.perf_counter() - prep.started) * 1000),
                },
                error=error,
            )
            if not (logged and self.intents and prep.intents):
                prep.trace.close_intents()  # no labels will be recorded for this question
        if logged and self.intents and prep.intents:
            self.intents.record(prep.query_id, prep.intents, on_result=prep.trace.record_intent)
        return cited

    def _log(
        self,
        prep: Prepared,
        *,
        question: str,
        filters: SearchFilters,
        k: int | None,
        session_id: str,
        answer: str,
        llm_used: bool,
        cited: list[int],
    ) -> None:
        retrieved = [{"url": d.metadata["url"], "category": d.metadata["category"]} for d in prep.docs]
        with get_engine().begin() as conn:
            conn.execute(
                text(
                    """INSERT INTO query_log (id, session_id, query, filters, trace_id, retrieved,
                         retrieved_categories, answered, llm_used, cached, latency_ms)
                       VALUES (:id, :sid, :q, CAST(:filters AS jsonb), :trace_id, CAST(:retrieved AS jsonb), :cats,
                         :answered, :llm_used, :cached, :latency)"""
                ),
                {
                    "id": prep.query_id,
                    "sid": session_id,
                    "q": question,
                    "filters": json.dumps(_filters_json(filters, k)),
                    "trace_id": prep.trace.trace_id if prep.trace.active else None,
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
            try:
                answer = self.rag.generate(question, prep.docs, trace=prep.trace).strip()
            except Exception as exc:
                prep.trace.end(error=f"generation failed: {type(exc).__name__}")
                raise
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
        error: str | None = None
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
                for piece in self.rag.stream(question, prep.docs, trace=prep.trace):
                    if piece:
                        parts.append(piece)
                        yield sse("token", {"text": piece})
        except Exception as exc:
            log.exception("answer generation failed")
            yield sse("error", {"message": "The answer could not be written. Please try again."})
            llm_used = False  # don't cache a half answer
            error = f"generation failed: {type(exc).__name__}"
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
                error=error,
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
        updated = bool(getattr(result, "rowcount", 0))
        if updated:
            score_feedback(query_id, value)
        return updated


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
