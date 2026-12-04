"""Command-line interface: `uv run dnd --help`."""

import json
import logging
from pathlib import Path
from typing import Annotated, cast

import typer

from dnd_search.config import get_settings

app = typer.Typer(help="D&D 5e rules search: ingest the wiki, search it, ask questions.", no_args_is_help=True)
db_app = typer.Typer(help="Database commands.", no_args_is_help=True)
ingest_app = typer.Typer(help="Mirror the wiki and build the search index.", no_args_is_help=True)
app.add_typer(db_app, name="db")
app.add_typer(ingest_app, name="ingest")
auth_app = typer.Typer(help="Login password.", no_args_is_help=True)
logs_app = typer.Typer(help="Query log maintenance.", no_args_is_help=True)
app.add_typer(auth_app, name="auth")
app.add_typer(logs_app, name="logs")


@app.callback()
def _setup(verbose: Annotated[bool, typer.Option("--verbose", "-v")] = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


@db_app.command("upgrade")
def db_upgrade() -> None:
    """Create or update the database schema (Alembic migrations)."""
    from dnd_search.db.session import upgrade

    upgrade()
    typer.echo("database is up to date")


@ingest_app.command("crawl")
def ingest_crawl(
    full: Annotated[bool, typer.Option(help="Re-fetch every page, not only changed ones.")] = False,
    limit: Annotated[int | None, typer.Option(help="Fetch at most this many pages (for testing).")] = None,
    only: Annotated[str | None, typer.Option(help="Only pages whose slug starts with this, e.g. 'spell:'.")] = None,
) -> None:
    """Download new and changed wiki pages into raw_pages."""
    from dnd_search.ingest.crawl import crawl

    stats = crawl(get_settings(), full=full, limit=limit, only_prefix=only)
    typer.echo(json.dumps({k: v for k, v in vars(stats).items() if k != "error_list"}, indent=2))


@ingest_app.command("index")
def ingest_index(
    force: Annotated[bool, typer.Option(help="Re-chunk every page (embeddings are still reused).")] = False,
) -> None:
    """Chunk changed pages and embed new chunks."""
    from dnd_search.ingest.index import build_index

    stats = build_index(get_settings(), force=force)
    typer.echo(json.dumps({k: v for k, v in vars(stats).items() if k != "errors"}, indent=2))
    if stats.errors:
        typer.echo(f"{len(stats.errors)} batch(es) failed; run the command again to retry them", err=True)
        raise typer.Exit(1)


@ingest_app.command("run")
def ingest_run(full: Annotated[bool, typer.Option(help="Re-fetch every page.")] = False) -> None:
    """Crawl the wiki, then update the index (what the scheduled job runs)."""
    ingest_crawl(full=full, limit=None, only=None)
    ingest_index(force=False)


@ingest_app.command("export")
def ingest_export(path: Annotated[Path | None, typer.Argument()] = None) -> None:
    """Write all mirrored pages to a gzipped JSONL snapshot (default: data/snapshot/pages.jsonl.gz)."""
    from dnd_search.ingest.snapshot import export_snapshot

    target = path or get_settings().snapshot_path
    typer.echo(f"exported {export_snapshot(target)} pages to {target}")


@ingest_app.command("import")
def ingest_import(path: Annotated[Path | None, typer.Argument()] = None) -> None:
    """Load pages from a snapshot (no network needed). Run `dnd ingest index` afterwards."""
    from dnd_search.ingest.snapshot import import_snapshot

    source = path or get_settings().snapshot_path
    typer.echo(f"imported {import_snapshot(source)} pages from {source}")


def _filters(categories: list[str] | None, include_ua: bool, include_homebrew: bool):
    from dnd_search.retrieval.hybrid import SearchFilters

    return SearchFilters(categories=categories or None, include_ua=include_ua, include_homebrew=include_homebrew)


@app.command("search")
def search_cmd(
    query: str,
    mode: Annotated[str, typer.Option(help="hybrid, fts or vector")] = "hybrid",
    k: int = 8,
    category: Annotated[list[str] | None, typer.Option("--category", "-c")] = None,
    include_ua: bool = False,
    include_homebrew: bool = False,
) -> None:
    """Search the index and print the ranked chunks (no LLM)."""
    from dnd_search.ingest.embed import get_embedder
    from dnd_search.retrieval.hybrid import Mode, search

    settings = get_settings()
    embedder = get_embedder(settings) if mode != "fts" else None
    hits = search(
        query,
        settings=settings,
        embedder=embedder,
        mode=cast(Mode, mode),
        k=k,  # type: ignore[arg-type]
        filters=_filters(category, include_ua, include_homebrew),
    )
    for i, h in enumerate(hits, 1):
        where = f" › {h.heading_path}" if h.heading_path else ""
        typer.echo(f"{i:2}. {h.score:.4f}  fts={h.fts_rank} vec={h.vec_rank}  [{h.category}] {h.title}{where}")
        typer.echo(f"     {h.page_url}")


@app.command("ask")
def ask_cmd(
    question: str,
    k: int = 8,
    category: Annotated[list[str] | None, typer.Option("--category", "-c")] = None,
    include_ua: bool = False,
    include_homebrew: bool = False,
) -> None:
    """Answer a question with citations."""
    from dnd_search.ingest.embed import get_embedder
    from dnd_search.rag.chain import RagService, build_llm

    settings = get_settings()
    rag = RagService(settings, get_embedder(settings), build_llm(settings))
    from dnd_search.observability import flush

    try:
        result = rag.ask(question, filters=_filters(category, include_ua, include_homebrew), k=k)
    finally:
        flush()
    typer.echo(result.answer)
    typer.echo("\nSources:")
    for c in result.citations:
        where = f" › {c.heading_path}" if c.heading_path else ""
        typer.echo(f"  [{c.number}] {c.title}{where} — {c.url}")
    typer.echo(f"\n({result.latency_ms} ms)")


@app.command("serve")
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: Annotated[bool, typer.Option(help="Restart on code changes (development).")] = False,
) -> None:
    """Run the API server."""
    import uvicorn

    uvicorn.run("dnd_search.api.main:create_app", factory=True, host=host, port=port, reload=reload)


@auth_app.command("hash-password")
def auth_hash_password() -> None:
    """Print the APP_PASSWORD_HASH for a new shared password (asks without echoing it)."""
    from dnd_search.api.auth import hash_password

    password = typer.prompt("New password", hide_input=True, confirmation_prompt=True)
    if len(password) < 8:
        typer.echo("Use at least 8 characters.", err=True)
        raise typer.Exit(1)
    typer.echo(f"APP_PASSWORD_HASH='{hash_password(password)}'")
    typer.echo("Put it in .env (or Key Vault) and bump PASSWORD_VERSION to log everyone out.", err=True)


@logs_app.command("purge")
def logs_purge(days: Annotated[int | None, typer.Option(help="Keep this many days.")] = None) -> None:
    """Delete query log rows older than QUERY_LOG_RETENTION_DAYS (default 90) and stale cached answers."""
    from sqlalchemy import text

    from dnd_search.db.session import get_engine

    settings = get_settings()
    keep = days if days is not None else settings.query_log_retention_days
    with get_engine().begin() as conn:
        logs = conn.execute(
            text("DELETE FROM query_log WHERE ts < now() - make_interval(days => :d)"), {"d": keep}
        ).rowcount
        cache = conn.execute(
            text("DELETE FROM answer_cache WHERE created_at < now() - make_interval(days => :d)"),
            {"d": settings.answer_cache_ttl_days},
        ).rowcount
    typer.echo(f"deleted {logs} query log rows older than {keep} days and {cache} stale cached answers")
