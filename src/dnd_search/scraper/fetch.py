"""A polite HTTP client: one request at a time, a fixed delay between requests, retries with backoff."""

import time
from dataclasses import dataclass

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from dnd_search.config import Settings


class RetryableHTTPError(Exception):
    pass


@dataclass
class FetchResult:
    url: str
    status_code: int
    text: str
    location: str | None = None  # for redirects

    @property
    def is_redirect(self) -> bool:
        return 300 <= self.status_code < 400


class PoliteFetcher:
    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.delay = settings.crawl_delay_s
        self.client = client or httpx.Client(
            headers={"User-Agent": settings.user_agent},
            timeout=settings.http_timeout_s,
            follow_redirects=False,  # wikidot uses 301s for old pages; we record them instead
        )
        self._last_request = 0.0

    def _wait_turn(self) -> None:
        elapsed = time.monotonic() - self._last_request
        if elapsed < self.delay:
            time.sleep(self.delay - elapsed)
        self._last_request = time.monotonic()

    @retry(
        retry=retry_if_exception_type((RetryableHTTPError, httpx.TransportError)),
        wait=wait_exponential(multiplier=2, min=2, max=60),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def get(self, url: str) -> FetchResult:
        self._wait_turn()
        response = self.client.get(url)
        if response.status_code == 429 or response.status_code >= 500:
            raise RetryableHTTPError(f"{response.status_code} for {url}")
        return FetchResult(
            url=url,
            status_code=response.status_code,
            text=response.text,
            location=response.headers.get("location"),
        )

    def close(self) -> None:
        self.client.close()
