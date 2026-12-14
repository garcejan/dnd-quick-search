"""Shared fixtures. Database tests use a separate `dnd_test` database, never the dev data."""

import os
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

FIXTURES = Path(__file__).parent / "fixtures"
TEST_DB_URL = os.getenv("TEST_DATABASE_URL", "postgresql+psycopg://dnd:dnd@localhost:5433/dnd_test")


def fixture_html(slug: str) -> str:
    return (FIXTURES / "pages" / f"{slug.replace(':', '__')}.html").read_text()


def _ensure_database(url: str) -> bool:
    """Create the test database if needed. Returns False when Postgres isn't reachable."""
    target = make_url(url)
    admin = create_engine(target.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": target.database}).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{target.database}"'))
        return True
    except Exception:
        return False
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def db_url() -> str:
    if not _ensure_database(TEST_DB_URL):
        pytest.skip(f"Postgres not reachable at {make_url(TEST_DB_URL).render_as_string()}")
    return TEST_DB_URL


@pytest.fixture
def settings(db_url, monkeypatch):
    """Settings pointing at the test database, with fake embeddings (no API calls)."""
    from dnd_search.config import get_settings
    from dnd_search.db.session import get_engine, upgrade

    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("EMBED_PROVIDER", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-used")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")  # beats a key in .env: no tracing unless a test asks
    monkeypatch.setenv("INTENT_CLASSIFIERS", "rules")  # no Cloudflare / TypeSafe calls from tests
    for name in ("CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN", "TYPESAFE_API_KEY"):
        monkeypatch.setenv(name, "")  # beats keys in .env, even if a test turns clef or jev on
    monkeypatch.setenv("INTENT_ACTIVE", "rules")
    get_settings.cache_clear()
    get_engine.cache_clear()
    upgrade(db_url)
    with get_engine().begin() as conn:
        conn.execute(
            text(
                "TRUNCATE chunks, raw_pages, ingest_runs, query_log, answer_cache, fts_lexemes, inference_usage "
                "RESTART IDENTITY CASCADE"
            )
        )
    yield get_settings()
    get_settings.cache_clear()
    get_engine.cache_clear()
