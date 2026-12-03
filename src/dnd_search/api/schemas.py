from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from dnd_search.taxonomy import CATEGORIES

Category = Literal[CATEGORIES]  # type: ignore[valid-type]


class Filters(BaseModel):
    categories: list[Category] | None = Field(default=None, max_length=len(CATEGORIES))
    include_ua: bool = False
    include_homebrew: bool = False


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    filters: Filters = Field(default_factory=Filters)
    k: int | None = Field(default=None, ge=1, le=10)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    filters: Filters = Field(default_factory=Filters)
    k: int | None = Field(default=None, ge=1, le=10)
    mode: Literal["hybrid", "fts", "vector"] = "hybrid"


class SourceOut(BaseModel):
    number: int
    title: str
    url: str
    heading_path: str | None
    category: str
    score: float | None


class AskResponse(BaseModel):
    query_id: str
    answer: str
    sources: list[SourceOut]
    cited: list[int]  # source numbers the answer cites, in order of first mention
    cached: bool
    limited: bool  # true when the daily answer limit was reached and only sources are returned
    latency_ms: int


class LoginRequest(BaseModel):
    password: str = Field(max_length=200)


class CategoryOut(BaseModel):
    id: str
    label: str


class SessionOut(BaseModel):
    authenticated: bool
    auth_enabled: bool
    categories: list[CategoryOut]
    examples: list[str]
    pages: int | None = None  # only when logged in
    chunks: int | None = None


class FeedbackRequest(BaseModel):
    query_id: UUID
    value: Literal[1, -1]


class SearchHitOut(BaseModel):
    title: str
    url: str
    heading_path: str | None
    category: str
    score: float
    fts_rank: int | None
    vec_rank: int | None
    content: str


class SearchResponse(BaseModel):
    hits: list[SearchHitOut]
