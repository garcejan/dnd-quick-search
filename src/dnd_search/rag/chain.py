"""The RAG chain: retrieve → format numbered sources → prompt → Gemini → answer with citations."""

import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda, RunnablePassthrough

from dnd_search.config import Settings
from dnd_search.ingest.embed import Embedder
from dnd_search.observability import AskTrace, get_callbacks
from dnd_search.rag.prompts import PROMPT
from dnd_search.retrieval.hybrid import HybridRetriever, SearchFilters

CITATION_RE = re.compile(r"\[(\d{1,2})\]")


def build_llm(settings: Settings) -> BaseChatModel:
    if settings.google_api_key is None:
        raise RuntimeError("GOOGLE_API_KEY is not set (put it in .env or the environment)")
    kwargs: dict[str, Any] = {
        "temperature": settings.chat_temperature,
        "max_output_tokens": settings.chat_max_output_tokens,
        "google_api_key": settings.google_api_key.get_secret_value(),
        "timeout": settings.chat_timeout_s,
        "max_retries": settings.chat_max_retries,
    }
    if settings.chat_thinking_budget is not None:
        kwargs["thinking_budget"] = settings.chat_thinking_budget
    return init_chat_model(settings.chat_model, **kwargs)


def format_docs(docs: list[Document]) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata
        where = f"{m['title']} › {m['heading_path']}" if m.get("heading_path") else m["title"]
        parts.append(f"[{i}] {where} ({m['url']})\n{doc.page_content}")
    return "\n\n---\n\n".join(parts) if parts else "(no sources found)"


@dataclass
class Citation:
    number: int
    title: str
    url: str
    heading_path: str | None
    snippet: str


@dataclass
class AskResult:
    answer: str
    citations: list[Citation]
    sources: list[Document] = field(default_factory=list)
    latency_ms: int = 0


def extract_citations(answer: str, docs: list[Document]) -> list[Citation]:
    """Sources the answer actually cites, in order of first mention."""
    seen: list[int] = []
    for match in CITATION_RE.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(docs) and n not in seen:
            seen.append(n)
    citations = []
    for n in seen:
        m = docs[n - 1].metadata
        body = docs[n - 1].page_content.split("\n\n", 1)[-1]
        citations.append(Citation(n, m["title"], m["url"], m.get("heading_path"), body[:240]))
    return citations


def build_chain(retriever: HybridRetriever, llm: BaseChatModel) -> Runnable:
    """Input {"question": str} → output {"question", "docs", "answer"}."""
    generate = (
        {"context": lambda x: format_docs(x["docs"]), "question": lambda x: x["question"]}
        | PROMPT
        | llm
        | StrOutputParser()
    )
    return RunnablePassthrough.assign(docs=RunnableLambda(lambda x: x["question"]) | retriever).assign(answer=generate)


class RagService:
    """Holds the embedder and LLM once; builds a retriever per request (filters and k vary)."""

    def __init__(self, settings: Settings, embedder: Embedder, llm: BaseChatModel):
        self.settings = settings
        self.embedder = embedder
        self.llm = llm

    def retriever(self, filters: SearchFilters | None = None, k: int | None = None) -> HybridRetriever:
        return HybridRetriever(settings=self.settings, embedder=self.embedder, filters=filters, k=k)

    def ask(
        self,
        question: str,
        filters: SearchFilters | None = None,
        k: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AskResult:
        start = time.perf_counter()
        chain = build_chain(self.retriever(filters, k), self.llm)
        out = chain.invoke(
            {"question": question},
            config={"callbacks": get_callbacks(), "run_name": "dnd-ask", "metadata": metadata or {}},
        )
        answer = out["answer"].strip()
        return AskResult(
            answer=answer,
            citations=extract_citations(answer, out["docs"]),
            sources=out["docs"],
            latency_ms=int((time.perf_counter() - start) * 1000),
        )

    # The web API splits retrieval from generation so it can send sources first, use the answer cache,
    # and stream tokens. `trace` puts both runs under one Langfuse trace (see observability.AskTrace).
    def _config(self, run_name: str, trace: AskTrace | None) -> RunnableConfig:
        if trace is None:
            return {"callbacks": get_callbacks(), "run_name": run_name}
        return {"callbacks": trace.callbacks(), "run_name": run_name, "metadata": trace.metadata()}

    def retrieve(
        self,
        question: str,
        filters: SearchFilters | None = None,
        k: int | None = None,
        trace: AskTrace | None = None,
    ) -> list[Document]:
        return self.retriever(filters, k).invoke(question, config=self._config("dnd-retrieve", trace))

    def _generator(self) -> Runnable:
        return PROMPT | self.llm | StrOutputParser()

    def generate(self, question: str, docs: list[Document], trace: AskTrace | None = None) -> str:
        return self._generator().invoke(
            {"context": format_docs(docs), "question": question}, config=self._config("dnd-generate", trace)
        )

    def stream(self, question: str, docs: list[Document], trace: AskTrace | None = None) -> Iterator[str]:
        yield from self._generator().stream(
            {"context": format_docs(docs), "question": question}, config=self._config("dnd-generate", trace)
        )
