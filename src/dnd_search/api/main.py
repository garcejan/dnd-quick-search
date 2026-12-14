"""FastAPI app: the web UI (a built React app), shared-password login, and the JSON API.

Web:     GET /  and /assets/* (the frontend from `frontend/`, built into web/dist)
Login:   GET /session, POST /login, POST /logout
API:     POST /ask, POST /ask/stream (Server-Sent Events), POST /search, POST /feedback
Health:  GET /healthz, GET /readyz

The page itself holds nothing secret. Every API route except /session, /login, /healthz and /readyz
needs a valid session (PLAN.md §7.2). Run locally with `uv run dnd serve`.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from dnd_search.api.auth import COOKIE_NAME, Auth, require_session
from dnd_search.api.limits import RateLimiter, client_ip, enforce
from dnd_search.api.qa import QAService
from dnd_search.api.schemas import (
    AskRequest,
    AskResponse,
    CategoryOut,
    FeedbackRequest,
    Filters,
    LoginRequest,
    SearchHitOut,
    SearchRequest,
    SearchResponse,
    SessionOut,
)
from dnd_search.config import Settings, get_settings
from dnd_search.db.session import get_engine
from dnd_search.intent.registry import IntentRunner
from dnd_search.observability import flush as flush_traces
from dnd_search.rag.chain import RagService, build_llm
from dnd_search.retrieval.hybrid import SearchFilters, search
from dnd_search.taxonomy import CATEGORIES

log = logging.getLogger(__name__)

MINUTE, HOUR, DAY = 60, 3600, 86400

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
    "font-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)
NO_UI = "The web UI is not built yet. Run: npm --prefix frontend ci && npm --prefix frontend run build"

EXAMPLES = [
    "How much damage does Fireball deal?",
    "How can I stop an enemy from casting a spell?",
    "What does the Sentinel feat do?",
    "When does a fighter get Action Surge?",
]
CATEGORY_LABELS = {
    "spell": "Spells",
    "class": "Classes",
    "subclass": "Subclasses",
    "lineage": "Lineages",
    "feat": "Feats",
    "background": "Backgrounds",
    "item": "Items",
    "rules": "Optional rules",
    "list": "Lists",
    "other": "Other",
}


class SecurityMiddleware(BaseHTTPMiddleware):
    """Blocks cross-site POSTs (Origin check) and adds security headers to every response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            if origin and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-site request blocked"}, status_code=403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = CSP
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        return response


def _filters(f: Filters) -> SearchFilters:
    return SearchFilters(
        categories=list(f.categories) if f.categories else None,
        include_ua=f.include_ua,
        include_homebrew=f.include_homebrew,
    )


def create_app(
    settings: Settings | None = None, rag: RagService | None = None, intents: IntentRunner | None = None
) -> FastAPI:
    """Build the app. Tests pass their own `rag` (fake embedder and LLM)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        if app.state.intents is not None:
            app.state.intents.shutdown()  # save the labels still being computed
        flush_traces()  # send buffered Langfuse spans before the process exits

    app = FastAPI(
        title="D&D 5e Rules Search",
        version="0.2.0",
        docs_url="/docs" if settings.env == "local" else None,
        lifespan=lifespan,
    )
    app.add_middleware(SecurityMiddleware)
    dist: Path = settings.web_dist_dir
    if (dist / "assets").is_dir():
        # File names carry a content hash, so browsers may keep them for a year.
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

    app.state.settings = settings
    app.state.auth = Auth(settings)
    app.state.limiter = RateLimiter()
    app.state.rag = rag
    app.state.intents = intents

    def get_rag(request: Request) -> RagService:
        if request.app.state.rag is None:  # built on first use, so /healthz works before models load
            from dnd_search.ingest.embed import get_embedder

            request.app.state.rag = RagService(settings, get_embedder(settings), build_llm(settings))
        return request.app.state.rag

    def get_intents(request: Request) -> IntentRunner | None:
        if request.app.state.intents is None and settings.intent_classifiers.strip():
            request.app.state.intents = IntentRunner.from_settings(settings, get_engine())
        return request.app.state.intents

    def get_qa(rag: RagService = Depends(get_rag), intents: IntentRunner | None = Depends(get_intents)) -> QAService:
        return QAService(settings, rag, intents)

    def limit(request: Request, name: str, limits: list[tuple[int, int]]) -> None:
        enforce(request.app.state.limiter, f"{name}:{client_ip(request)}", limits)

    # ---------- web UI ----------

    @app.get("/", response_model=None)
    def index() -> Response:
        page = dist / "index.html"
        if not page.is_file():
            return PlainTextResponse(NO_UI, status_code=503)
        return FileResponse(page, headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False, response_model=None)
    def favicon() -> Response:
        icon = dist / "favicon.svg"
        if not icon.is_file():
            raise HTTPException(404)
        return FileResponse(icon, headers={"Cache-Control": "public, max-age=86400"})

    @app.get("/login", include_in_schema=False)
    def login_page() -> RedirectResponse:  # old bookmarks: the app shows the login itself
        return RedirectResponse("/", status_code=308)

    # ---------- login ----------

    @app.get("/session", response_model=SessionOut)
    def session(request: Request) -> SessionOut:
        """What the page needs before it draws: logged in or not, plus the search options."""
        out = SessionOut(
            authenticated=app.state.auth.session_id(request) is not None,
            auth_enabled=app.state.auth.enabled,
            categories=[CategoryOut(id=c, label=CATEGORY_LABELS[c]) for c in CATEGORIES],
            examples=EXAMPLES,
        )
        if out.authenticated:
            try:
                with get_engine().connect() as conn:
                    row = conn.execute(
                        text(
                            "SELECT count(DISTINCT page_url) AS pages, count(*) AS chunks "
                            "FROM chunks WHERE embedding IS NOT NULL"
                        )
                    ).one()
                out.pages, out.chunks = row.pages, row.chunks
            except Exception:
                log.exception("could not count the index")
        return out

    @app.post("/login", status_code=204, response_model=None)
    async def login(req: LoginRequest, request: Request) -> Response:
        retry_after = app.state.limiter.hit(
            f"login:{client_ip(request)}", [(settings.login_per_minute, MINUTE), (settings.login_per_hour, HOUR)]
        )
        if retry_after is not None:
            return JSONResponse(
                {"detail": "Too many attempts.", "retry_after": retry_after},
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )
        if not await asyncio.to_thread(app.state.auth.check_password, req.password):
            log.warning("failed login from %s", client_ip(request))
            await asyncio.sleep(settings.login_failure_delay_s)
            return JSONResponse({"detail": "Wrong password."}, status_code=401)
        response = Response(status_code=204)
        response.set_cookie(value=app.state.auth.new_session_cookie(), **app.state.auth.cookie_kwargs())
        return response

    @app.post("/logout", status_code=204)
    def logout() -> Response:
        response = Response(status_code=204)
        response.delete_cookie(COOKIE_NAME, path="/")
        return response

    # ---------- health ----------

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz() -> dict[str, object]:
        try:
            with get_engine().connect() as conn:
                chunks = conn.execute(text("SELECT count(*) FROM chunks WHERE embedding IS NOT NULL")).scalar()
        except Exception as exc:
            raise HTTPException(503, f"database unavailable: {type(exc).__name__}") from exc
        if not chunks:
            raise HTTPException(503, "search index is empty; run `dnd ingest run`")
        return {"status": "ready", "chunks": chunks}

    # ---------- API ----------

    @app.post("/search", response_model=SearchResponse)
    def search_endpoint(
        req: SearchRequest, request: Request, _sid: str = Depends(require_session), rag: RagService = Depends(get_rag)
    ) -> SearchResponse:
        limit(request, "search", [(settings.search_per_minute, MINUTE)])
        hits = search(
            req.query, settings=settings, embedder=rag.embedder, mode=req.mode, k=req.k, filters=_filters(req.filters)
        )
        return SearchResponse(
            hits=[
                SearchHitOut(
                    title=h.title,
                    url=h.page_url,
                    heading_path=h.heading_path,
                    category=h.category,
                    score=h.score,
                    fts_rank=h.fts_rank,
                    vec_rank=h.vec_rank,
                    content=h.content,
                )
                for h in hits
            ]
        )

    def ask_limits(request: Request) -> None:
        limit(request, "ask", [(settings.ask_per_minute, MINUTE), (settings.ask_per_day, DAY)])

    @app.post("/ask", response_model=AskResponse)
    def ask_endpoint(
        req: AskRequest, request: Request, sid: str = Depends(require_session), qa: QAService = Depends(get_qa)
    ) -> AskResponse:
        ask_limits(request)
        return AskResponse(**qa.ask(req.question, _filters(req.filters), req.k, sid))

    @app.post("/ask/stream")
    def ask_stream(
        req: AskRequest, request: Request, sid: str = Depends(require_session), qa: QAService = Depends(get_qa)
    ) -> StreamingResponse:
        ask_limits(request)
        return StreamingResponse(
            qa.stream(req.question, _filters(req.filters), req.k, sid),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering
        )

    @app.post("/feedback", status_code=204)
    def feedback(
        req: FeedbackRequest, sid: str = Depends(require_session), qa: QAService = Depends(get_qa)
    ) -> Response:
        if not qa.feedback(req.query_id, req.value, sid):
            raise HTTPException(404, "unknown question")
        return Response(status_code=204)

    return app
