"""API and web tests: page serving, login, streaming answers, feedback, cache, limits, security headers.

Uses a fake LLM and fake embeddings against the test database (ENV=local, password "dev")."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models import FakeListChatModel
from pydantic import SecretStr
from sqlalchemy import text

from dnd_search.api.auth import hash_password
from dnd_search.api.main import create_app
from dnd_search.db.session import get_engine
from dnd_search.ingest.embed import get_embedder
from dnd_search.rag.chain import RagService
from tests.test_pipeline_db import BASE, ingested  # noqa: F401  (fixture)

pytestmark = pytest.mark.db

WEB_DIST = Path(__file__).parent / "fixtures" / "web_dist"  # stands in for the built frontend
ANSWER = "Fireball deals 8d6 fire damage in a 20-foot radius [1]."


class CountingLLM(FakeListChatModel):
    calls: int = 0

    def _call(self, *args, **kwargs):
        self.calls += 1
        return super()._call(*args, **kwargs)


def make_client(settings, **overrides) -> tuple[TestClient, CountingLLM]:
    settings = settings.model_copy(update={"login_failure_delay_s": 0, "web_dist_dir": WEB_DIST, **overrides})
    llm = CountingLLM(responses=[ANSWER])
    rag = RagService(settings, get_embedder(settings), llm)
    return TestClient(create_app(settings, rag=rag)), llm


def login(client: TestClient, password: str = "dev"):
    return client.post("/login", json={"password": password})


@pytest.fixture
def anon(ingested):  # noqa: F811
    client, _ = make_client(ingested[0])
    return client


@pytest.fixture
def client(ingested):  # noqa: F811
    client, _ = make_client(ingested[0])
    assert login(client).status_code == 204
    return client


def stream_events(response) -> list[tuple[str, dict]]:
    events = []
    for block in response.text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append((lines["event"], json.loads(lines["data"])))
    return events


# ---------- login ----------


def test_page_is_public_but_api_needs_login(anon):
    page = anon.get("/")
    assert page.status_code == 200 and '<div id="root">' in page.text
    assert page.headers["cache-control"] == "no-cache"
    assert anon.get("/assets/app.js").status_code == 200
    session = anon.get("/session").json()
    assert session["authenticated"] is False and session["auth_enabled"] is True
    assert session["pages"] is None  # nothing about the index before login
    assert {"id": "spell", "label": "Spells"} in session["categories"]
    assert anon.post("/ask", json={"question": "fireball"}).status_code == 401
    assert anon.post("/ask/stream", json={"question": "fireball"}).status_code == 401
    assert anon.post("/search", json={"query": "fireball"}).status_code == 401
    assert anon.get("/healthz").status_code == 200
    old_login = anon.get("/login", follow_redirects=False)
    assert old_login.status_code == 308 and old_login.headers["location"] == "/"


def test_missing_ui_build_says_how_to_build_it(ingested):  # noqa: F811
    client, _ = make_client(ingested[0], web_dist_dir=Path("/nonexistent"))
    r = client.get("/")
    assert r.status_code == 503 and "npm" in r.text
    assert client.get("/healthz").status_code == 200


def test_wrong_password(anon):
    r = login(anon, "nope")
    assert r.status_code == 401
    assert r.json()["detail"] == "Wrong password."
    assert "dnd_session" not in r.cookies


def test_login_sets_strict_httponly_cookie_and_logout_clears_it(anon):
    r = login(anon)
    assert r.status_code == 204
    cookie = r.headers["set-cookie"]
    assert "HttpOnly" in cookie and "SameSite=strict" in cookie
    session = anon.get("/session").json()
    assert session["authenticated"] is True
    assert session["pages"] > 0 and session["chunks"] >= session["pages"]
    assert anon.post("/logout").status_code == 204
    assert anon.get("/session").json()["authenticated"] is False
    assert anon.post("/search", json={"query": "fireball"}).status_code == 401


def test_tampered_cookie_is_rejected(anon):
    login(anon)
    cookie = anon.cookies.get("dnd_session")
    i = len(cookie) // 2  # change one character inside the signed payload
    anon.cookies.clear()
    anon.cookies.set("dnd_session", cookie[:i] + ("A" if cookie[i] != "A" else "B") + cookie[i + 1 :])
    assert anon.post("/search", json={"query": "fireball"}).status_code == 401


def test_password_version_bump_logs_everyone_out(ingested):  # noqa: F811
    settings = ingested[0].model_copy(update={"session_secret": SecretStr("s" * 40)})
    old, _ = make_client(settings)
    login(old)
    cookie = old.cookies.get("dnd_session")
    new, _ = make_client(settings, password_version=2)
    new.cookies.set("dnd_session", cookie)
    assert new.post("/search", json={"query": "fireball"}).status_code == 401


def test_configured_password_hash(ingested):  # noqa: F811
    client, _ = make_client(ingested[0], app_password_hash=SecretStr(hash_password("correct horse")))
    assert login(client, "dev").status_code == 401
    assert login(client, "correct horse").status_code == 204


def test_login_is_rate_limited(ingested):  # noqa: F811
    client, _ = make_client(ingested[0], login_per_minute=3)
    codes = [login(client, "wrong").status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]
    limited = login(client, "dev")  # even the right password waits
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) > 0 and limited.json()["retry_after"] > 0


def test_auth_cannot_be_disabled_outside_local(ingested):  # noqa: F811
    with pytest.raises(RuntimeError, match="only allowed with ENV=local"):
        make_client(ingested[0], auth_enabled=False, env="prod")
    with pytest.raises(RuntimeError, match="APP_PASSWORD_HASH must be set"):
        make_client(ingested[0], env="prod")


def test_cross_site_post_is_blocked(client):
    r = client.post("/ask", json={"question": "fireball"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


def test_security_headers(anon):
    r = anon.get("/")
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


# ---------- answers ----------


def test_health_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["chunks"] > 0


def test_stream_sends_sources_tokens_done_and_logs_query(client):
    r = client.post("/ask/stream", json={"question": "How much damage does Fireball do?"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = stream_events(r)
    names = [e for e, _ in events]
    assert names[0] == "sources" and names[-1] == "done" and "token" in names
    answer = "".join(d["text"] for e, d in events if e == "token")
    assert answer == ANSWER
    sources = events[0][1]["sources"]
    assert f"{BASE}/spell:fireball" in {s["url"] for s in sources}
    done = events[-1][1]
    assert done["cited"] == [1] and done["cached"] is False
    with get_engine().connect() as conn:
        row = conn.execute(text("SELECT query, llm_used, answered, session_id FROM query_log")).one()
    assert row.query == "How much damage does Fireball do?"
    assert row.llm_used and row.answered and row.session_id


def test_second_identical_question_comes_from_cache(ingested):  # noqa: F811
    client, llm = make_client(ingested[0])
    login(client)
    first = client.post("/ask", json={"question": "Fireball damage?"}).json()
    second = client.post("/ask", json={"question": "  fireball   DAMAGE? "}).json()
    assert llm.calls == 1
    assert second["cached"] is True and second["answer"] == first["answer"]
    assert second["sources"] == first["sources"]


def test_daily_answer_limit_returns_sources_only(ingested):  # noqa: F811
    client, llm = make_client(ingested[0], daily_llm_answers=0)
    login(client)
    body = client.post("/ask", json={"question": "Fireball damage?"}).json()
    assert llm.calls == 0
    assert body["limited"] is True
    assert "limit" in body["answer"]
    assert body["sources"]


def test_ask_is_rate_limited(ingested):  # noqa: F811
    client, _ = make_client(ingested[0], ask_per_minute=2)
    login(client)
    codes = [client.post("/ask", json={"question": f"fireball {i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]
    assert int(client.post("/ask", json={"question": "x"}).headers["retry-after"]) > 0


def test_feedback_only_for_own_question(ingested):  # noqa: F811
    client, _ = make_client(ingested[0])
    login(client)
    query_id = client.post("/ask", json={"question": "Fireball damage?"}).json()["query_id"]
    assert client.post("/feedback", json={"query_id": query_id, "value": 1}).status_code == 204
    with get_engine().connect() as conn:
        assert conn.execute(text("SELECT feedback FROM query_log")).scalar_one() == 1
    other, _ = make_client(ingested[0])
    login(other)
    assert other.post("/feedback", json={"query_id": query_id, "value": -1}).status_code == 404
    assert client.post("/feedback", json={"query_id": query_id, "value": 5}).status_code == 422


def test_search_endpoint(client):
    r = client.post("/search", json={"query": "fireball", "mode": "fts", "k": 3})
    assert r.status_code == 200
    assert r.json()["hits"][0]["url"] == f"{BASE}/spell:fireball"


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "x" * 501},
        {"question": "ok", "k": 50},
        {"question": "ok", "filters": {"categories": ["not-a-category"]}},
    ],
)
def test_input_validation(client, payload):
    assert client.post("/ask", json=payload).status_code == 422
