"""Embedding models: a local sentence-transformers model (default), Gemini, or a deterministic fake for tests."""

import logging
import time
from typing import Protocol

from langchain_core.embeddings import DeterministicFakeEmbedding
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from dnd_search.config import Settings

log = logging.getLogger(__name__)


class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _is_retryable(exc: BaseException) -> bool:
    text = str(exc)
    return any(code in text for code in ("429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE", "DEADLINE"))


_retry = retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_exponential(multiplier=2, min=4, max=120),
    stop=stop_after_attempt(8),
    before_sleep=lambda rs: log.warning("embedding call failed (%s), retrying", rs.outcome and rs.outcome.exception()),
    reraise=True,
)


# Queries are embedded during a user request: retry briefly, then let search fall back to full-text.
_retry_fast = retry(
    retry=retry_if_exception(_is_retryable),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
    stop=stop_after_attempt(2),
    reraise=True,
)


class GeminiEmbedder:
    def __init__(self, settings: Settings):
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        if settings.google_api_key is None:
            raise RuntimeError("GOOGLE_API_KEY is not set (put it in .env or the environment)")
        self.model_name = f"{settings.embed_model}@{settings.embed_dim}"
        self.dim = settings.embed_dim
        # Gemini counts every text in a batch as one request. On the free tier (100 requests/min)
        # set EMBED_REQUESTS_PER_MINUTE=90 so indexing paces itself instead of hitting 429s.
        self.rpm = settings.embed_requests_per_minute
        self.batch_size = min(settings.embed_batch_size, self.rpm) if self.rpm else settings.embed_batch_size
        self._client = GoogleGenerativeAIEmbeddings(  # type: ignore[call-arg]
            model=settings.embed_model, google_api_key=settings.google_api_key
        )
        self._window: list[tuple[float, int]] = []  # (time, texts) sent in the last minute

    def _wait_for_quota(self, n: int) -> None:
        if not self.rpm:
            return
        while True:
            now = time.monotonic()
            self._window = [(t, c) for t, c in self._window if now - t < 60]
            if sum(c for _, c in self._window) + n <= self.rpm:
                self._window.append((now, n))
                return
            time.sleep(max(0.5, 60 - (now - self._window[0][0])))

    @_retry
    def _embed_batch(self, texts: list[str], titles: list[str] | None) -> list[list[float]]:
        self._wait_for_quota(len(texts))
        return self._client.embed_documents(
            texts,
            batch_size=len(texts),
            task_type="RETRIEVAL_DOCUMENT",
            titles=titles,
            output_dimensionality=self.dim,
        )

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch_titles = titles[i : i + self.batch_size] if titles else None
            vectors.extend(self._embed_batch(texts[i : i + self.batch_size], batch_titles))
        return vectors

    @_retry_fast
    def embed_query(self, text: str) -> list[float]:
        return self._client.embed_query(text, task_type="RETRIEVAL_QUERY", output_dimensionality=self.dim)


class FakeEmbedder:
    """Deterministic hash-based vectors: no API calls, no meaning. For tests and offline runs."""

    def __init__(self, settings: Settings):
        self.model_name = f"fake@{settings.embed_dim}"
        self._fake = DeterministicFakeEmbedding(size=settings.embed_dim)

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        return self._fake.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._fake.embed_query(text)


class LocalEmbedder:
    """A sentence-transformers model run on this machine: no API key, no quotas, no cost per query.

    The model (~440 MB for bge-base) is downloaded from Hugging Face on first use and cached in
    ~/.cache/huggingface. Text beyond the model's 512-token window is cut off for the vector only;
    full-text search still sees the whole chunk.
    """

    def __init__(self, settings: Settings):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(settings.local_embed_model, device=settings.local_embed_device)
        dim = self._model.get_embedding_dimension()
        if dim != settings.embed_dim:
            raise RuntimeError(
                f"{settings.local_embed_model} makes {dim}-dimension vectors, but the database column is "
                f"vector({settings.embed_dim}); pick a {settings.embed_dim}-dimension model or add a migration"
            )
        self.model_name = f"local:{settings.local_embed_model}@{dim}"
        self.batch_size = settings.local_embed_batch_size
        self.query_prefix = settings.local_query_prefix

    def embed_documents(self, texts: list[str], titles: list[str] | None = None) -> list[list[float]]:
        vectors = self._model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self._model.encode(self.query_prefix + text, normalize_embeddings=True, show_progress_bar=False).tolist()


def get_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "fake":
        return FakeEmbedder(settings)
    if settings.embed_provider == "google":
        return GeminiEmbedder(settings)
    return LocalEmbedder(settings)
