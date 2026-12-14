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
intent_app = typer.Typer(help='Query classifiers ("System 1").', no_args_is_help=True)
stats_app = typer.Typer(help="Usage statistics from the query log.", no_args_is_help=True)
app.add_typer(intent_app, name="intent")
app.add_typer(stats_app, name="stats")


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


@intent_app.command("classify")
def intent_classify(
    question: str,
    classifier: Annotated[
        list[str] | None, typer.Option("--classifier", "-c", help="Default: INTENT_CLASSIFIERS.")
    ] = None,
) -> None:
    """Show what each classifier says about a question (nothing is saved)."""
    from dnd_search.db.session import get_engine
    from dnd_search.intent.registry import build_classifiers

    settings = get_settings()
    if classifier:
        settings = settings.model_copy(update={"intent_classifiers": ",".join(classifier)})
    for clf in build_classifiers(settings, get_engine()):
        r = clf.run(question)
        if r.intent is None:
            typer.echo(f"{clf.name:<9} {r.latency_ms:>5} ms  unknown  ({r.error})")
            continue
        i = r.intent
        extra = f" + {', '.join(i.secondary)}" if i.secondary else ""
        typer.echo(f"{clf.name:<9} {r.latency_ms:>5} ms  {i.primary}{extra}  conf={i.confidence:.2f}  {i.entities}")


@intent_app.command("usage")
def intent_usage(days: Annotated[int, typer.Option(help="How many UTC days to show.")] = 7) -> None:
    """Workers AI neurons used by Clef per UTC day, against INTENT_CLEF_DAILY_NEURONS (the stopper)."""
    from sqlalchemy import text

    from dnd_search.db.session import get_engine
    from dnd_search.intent.budget import CLOUDFLARE

    limit = get_settings().intent_clef_daily_neurons
    with get_engine().connect() as conn:
        rows = conn.execute(
            text(
                """SELECT day, calls, input_tokens, neurons, skipped, exhausted_at FROM inference_usage
                   WHERE provider = :p AND day > (now() AT TIME ZONE 'utc')::date - :days ORDER BY day DESC"""
            ),
            {"p": CLOUDFLARE, "days": days},
        ).all()
    typer.echo(f"Cloudflare Workers AI (Clef), daily budget {limit:,.0f} of the free 10,000 neurons; resets 00:00 UTC")
    if not rows:
        typer.echo("no calls counted yet")
        return
    typer.echo(f"{'day (UTC)':<11} {'calls':>6} {'tokens':>9} {'neurons':>9} {'budget':>7} {'skipped':>8}")
    for day, calls, tokens, neurons, skipped, exhausted in rows:
        share = f"{neurons / limit:.0%}" if limit else "-"
        note = "  Cloudflare: free allocation used up" if exhausted else ""
        typer.echo(f"{day!s:<11} {calls:>6} {tokens:>9,} {neurons:>9,.0f} {share:>7} {skipped:>8}{note}")


def _interval(since: str) -> str:
    unit = {"d": "days", "h": "hours", "w": "weeks"}.get(since[-1:])
    if unit is None or not since[:-1].isdigit():
        raise typer.BadParameter("use a number and d, h or w, e.g. 7d")
    return f"{int(since[:-1])} {unit}"


@stats_app.command("intents")
def stats_intents(
    since: Annotated[str, typer.Option(help="Time window, e.g. 24h, 7d, 4w.")] = "30d",
    top: Annotated[int, typer.Option(help="How many entities to list.")] = 10,
) -> None:
    """What people ask: category mix, most-asked things, 👎 per category, and how the classifiers compare."""
    from sqlalchemy import text

    from dnd_search.db.session import get_engine

    window = {"since": _interval(since)}
    recent = "c.created_at > now() - CAST(:since AS interval)"
    with get_engine().connect() as conn:
        total = conn.execute(
            text("SELECT count(*) FROM query_log WHERE ts > now() - CAST(:since AS interval)"), window
        ).scalar_one()
        mix = conn.execute(
            text(
                f"""SELECT c.primary_category AS category, count(*) AS n,
                      count(*) FILTER (WHERE q.feedback = -1) AS down, count(q.feedback) AS rated
                    FROM query_classifications c JOIN query_log q ON q.id = c.query_id
                    WHERE c.is_active AND {recent} GROUP BY 1 ORDER BY 2 DESC"""
            ),
            window,
        ).all()
        entities = conn.execute(
            text(
                f"""SELECT e AS entity, count(*) AS n FROM query_classifications c, unnest(c.entities) AS e
                    WHERE c.is_active AND {recent} GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT :top"""
            ),
            {**window, "top": top},
        ).all()
        classifiers = conn.execute(
            text(
                f"""SELECT c.classifier, c.classifier_version AS version, bool_or(c.is_active) AS active,
                      count(*) AS n, avg((c.error IS NOT NULL)::int) AS failed,
                      percentile_cont(0.5) WITHIN GROUP (ORDER BY c.latency_ms) AS p50,
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY c.latency_ms) AS p95,
                      avg((c.primary_category = ANY(q.retrieved_categories))::int)
                        FILTER (WHERE c.primary_category IN
                          ('spell','class','subclass','lineage','feat','background','item','rules')
                          AND q.retrieved_categories <> '{{}}') AS retrieval_agree,
                      avg((c.primary_category = a.primary_category)::int)
                        FILTER (WHERE NOT c.is_active AND a.primary_category <> 'unknown') AS active_agree
                    FROM query_classifications c
                    JOIN query_log q ON q.id = c.query_id
                    LEFT JOIN query_classifications a ON a.query_id = c.query_id AND a.is_active
                    WHERE {recent} GROUP BY 1, 2 ORDER BY 3 DESC, 4 DESC"""
            ),
            window,
        ).all()

    def pct(x) -> str:
        return "   -" if x is None else f"{100 * float(x):3.0f}%"

    typer.echo(f"Questions in the last {since}: {total}\n")
    classified = sum(r.n for r in mix)
    typer.echo("Category (active classifier)   questions   share   👎 of rated")
    for r in mix:
        down = f"{r.down}/{r.rated}" if r.rated else "-"
        typer.echo(f"  {r.category:<28} {r.n:>9}   {pct(r.n / classified)}   {down}")
    if not mix:
        typer.echo("  (no classified questions yet)")
    typer.echo("\nMost-asked things")
    for r in entities:
        typer.echo(f"  {r.n:>5}  {r.entity}")
    typer.echo("\nClassifier                          rows  failed   p50 ms   p95 ms  agrees w/ retrieval  w/ active")
    for r in classifiers:
        name = f"{r.classifier}{' *' if r.active else ''}"
        typer.echo(
            f"  {name:<12} {r.version[:20]:<20} {r.n:>5}  {pct(r.failed)}  {r.p50 or 0:>7.0f}  {r.p95 or 0:>7.0f}"
            f"  {pct(r.retrieval_agree):>19}  {pct(r.active_agree):>9}"
        )
    typer.echo("\n* active. 'agrees w/ retrieval': the predicted category is among the categories of the pages found.")
