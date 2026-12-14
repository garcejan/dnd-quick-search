"""Langfuse tracing against a local stand-in for the Langfuse API: no account, no network.

The SDK sends spans as OTLP/HTTP protobuf to {LANGFUSE_BASE_URL}/api/public/otel/v1/traces; the stand-in
records every request so the tests can check the trace tree a question produces."""

import gzip
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from sqlalchemy import text

from dnd_search import observability
from dnd_search.config import get_settings
from dnd_search.db.session import get_engine
from dnd_search.intent.budget import DailyBudget
from dnd_search.intent.registry import IntentRunner
from dnd_search.intent.rules import RulesClassifier
from tests.test_api import ANSWER, login, make_client, stream_events
from tests.test_intent import choice_answer, system_one
from tests.test_pipeline_db import ingested  # noqa: F401  (fixture)

pytestmark = pytest.mark.db


class _Recorder(BaseHTTPRequestHandler):
    def _reply(self) -> None:
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length) if length else b""
        if self.headers.get("content-encoding") == "gzip":
            body = gzip.decompress(body)
        self.server.requests.append((self.command, self.path, body))  # type: ignore[attr-defined]
        reply = b'{"successes": [], "errors": []}'
        self.send_response(207 if "ingestion" in self.path else 200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    do_POST = do_GET = _reply

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def langfuse(ingested, monkeypatch):  # noqa: F811  (after `ingested`, which turns tracing off)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Recorder)
    server.requests = []  # type: ignore[attr-defined]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # The SDK keeps one exporter per public key for the whole process, so each test needs its own key.
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", f"pk-lf-test-{server.server_port}")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    monkeypatch.setenv("LANGFUSE_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    get_settings.cache_clear()
    observability.shutdown()
    yield server
    observability.shutdown()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    get_settings.cache_clear()
    server.shutdown()


def _spans(server, client=None) -> list[dict]:
    if client is not None and client.app.state.intents is not None:
        client.app.state.intents.wait()  # classifier labels are added to the trace in the background
    observability.flush()
    spans = []
    for method, path, body in server.requests:
        if method != "POST" or not path.endswith("/otel/v1/traces"):
            continue
        request = ExportTraceServiceRequest.FromString(body)
        for resource in request.resource_spans:
            for scope in resource.scope_spans:
                for span in scope.spans:
                    attrs = {a.key: a.value for a in span.attributes}
                    spans.append(
                        {
                            "name": span.name,
                            "trace_id": span.trace_id.hex(),
                            "id": span.span_id.hex(),
                            "parent": span.parent_span_id.hex() or None,
                            "attrs": {
                                k: v.string_value or v.int_value or v.bool_value or v.double_value or v.array_value
                                for k, v in attrs.items()
                            },
                        }
                    )
    return spans


def _client(ingested, **overrides):  # noqa: F811
    client, llm = make_client(get_settings(), **overrides)
    assert login(client).status_code == 204
    return client, llm


def test_one_trace_per_question_with_retrieval_and_generation(langfuse):
    client, _ = _client(None)
    r = client.post("/ask/stream", json={"question": "How much damage does Fireball do?"})
    done = stream_events(r)[-1][1]
    spans = _spans(langfuse, client)

    trace_ids = {s["trace_id"] for s in spans}
    assert trace_ids == {done["query_id"].replace("-", "")}, "one trace, keyed by the query_log id"

    root = next(s for s in spans if s["name"] == "dnd-ask")
    by_id = {s["id"]: s for s in spans}
    # With only a trace id, the SDK gives the root a made-up parent id; Langfuse shows it as the trace root.
    assert root["parent"] not in by_id

    def top(span: dict) -> dict:  # the child of the root this span hangs under
        while by_id.get(span["parent"]) is not None and span["parent"] != root["id"]:
            span = by_id[span["parent"]]
        return span

    names = {s["name"] for s in spans}
    assert {"dnd-retrieve", "dnd-generate"} <= names
    for name in ("dnd-retrieve", "dnd-generate"):
        span = next(s for s in spans if s["name"] == name)
        assert span["parent"] == root["id"], f"{name} hangs under the root span"
    generations = [s for s in spans if s["attrs"].get("langfuse.observation.type") == "generation"]
    assert generations and all(top(g)["name"] == "dnd-generate" for g in generations)

    assert root["attrs"]["session.id"] or root["attrs"].get("langfuse.trace.session_id")
    with get_engine().connect() as conn:
        assert conn.execute(text("SELECT trace_id FROM query_log")).scalar_one() == root["trace_id"]
    output = json.loads(root["attrs"]["langfuse.observation.output"])
    assert output == {"answer": ANSWER}
    meta = {k.removeprefix("langfuse.observation.metadata."): v for k, v in root["attrs"].items() if "metadata." in k}
    assert meta["cached"] == "false" and meta["llm_used"] == "true" and meta["cited"] == "[1]"

    intent = next(s for s in spans if s["name"] == "intent-rules")
    assert intent["parent"] == root["id"]
    assert json.loads(intent["attrs"]["langfuse.observation.output"])["primary"] == "spell"
    tags = [v.string_value for v in intent["attrs"]["langfuse.trace.tags"].values]
    assert tags == ["intent:spell"], "the active classifier tags the trace"


def test_cached_answer_is_traced_without_generation(langfuse):
    client, llm = _client(None)
    client.post("/ask", json={"question": "Fireball damage?"})
    _spans(langfuse, client)  # send the first question's spans
    langfuse.requests.clear()
    second = client.post("/ask", json={"question": "fireball damage?"}).json()
    spans = _spans(langfuse, client)
    assert second["cached"] and llm.calls == 1
    assert sorted(s["name"] for s in spans) == ["dnd-ask", "intent-rules"], "no retrieval, no LLM"
    spans = [s for s in spans if s["name"] == "dnd-ask"]
    assert spans[0]["trace_id"] == second["query_id"].replace("-", "")
    assert spans[0]["attrs"]["langfuse.observation.metadata.cached"] == "true"


def test_feedback_becomes_a_score_on_the_trace(langfuse):
    client, _ = _client(None)
    query_id = client.post("/ask", json={"question": "Fireball damage?"}).json()["query_id"]
    assert client.post("/feedback", json={"query_id": query_id, "value": -1}).status_code == 204
    observability.flush()
    scores = [s for m, p, b in langfuse.requests if m == "POST" and p.endswith("/scores") for s in json.loads(b)]
    assert len(scores) == 1
    assert scores[0]["name"] == "user_feedback" and scores[0]["value"] == -1
    assert scores[0]["traceId"] == query_id.replace("-", "") and scores[0]["environment"] == "local"


def test_tracing_off_without_keys(ingested):  # noqa: F811
    assert observability.get_client() is None
    assert observability.get_callbacks() == []
    trace = observability.AskTrace(uuid.uuid4(), question="q")
    assert trace.callbacks() == [] and trace.metadata() == {}
    assert trace.active is False
    trace.end(output="x")  # no-op


def test_failed_generation_marks_the_trace_as_error(langfuse):
    from dnd_search.ingest.embed import get_embedder
    from dnd_search.rag.chain import RagService
    from tests.test_api import CountingLLM

    class BrokenLLM(CountingLLM):
        def _stream(self, *args, **kwargs):
            raise RuntimeError("503 UNAVAILABLE")

    client, _ = _client(None)
    settings = client.app.state.settings
    client.app.state.rag = RagService(settings, get_embedder(settings), BrokenLLM(responses=["x"]))
    events = stream_events(client.post("/ask/stream", json={"question": "Fireball damage?"}))
    assert [e for e, _ in events][-2:] == ["error", "done"]
    root = next(s for s in _spans(langfuse) if s["name"] == "dnd-ask")
    assert root["attrs"]["langfuse.observation.level"] == "ERROR"
    assert root["attrs"]["langfuse.observation.status_message"] == "generation failed: RuntimeError"


def test_decision_model_call_is_a_generation_under_its_intent_span(langfuse):
    respond = lambda request: httpx.Response(200, json=choice_answer("spell", {"class": 0.1, "spell": 0.9}))  # noqa: E731
    client, _ = _client(None)
    engine = get_engine()
    budget = DailyBudget(engine, limit=9000)
    clef = system_one(respond, budget=budget)
    client.app.state.intents = IntentRunner([RulesClassifier(engine), clef], active="clef", engine=engine)
    client.post("/ask", json={"question": "How much damage does Fireball do?"})
    spans = _spans(langfuse, client)

    root = next(s for s in spans if s["name"] == "dnd-ask")
    intent = next(s for s in spans if s["name"] == "intent-clef")
    assert intent["parent"] == root["id"]
    tags = [v.string_value for v in intent["attrs"]["langfuse.trace.tags"].values]
    assert tags == ["intent:spell"], "the active classifier still tags the trace, set when its label arrives"
    assert "langfuse.trace.tags" not in next(s for s in spans if s["name"] == "intent-rules")["attrs"]

    call = next(s for s in spans if s["name"] == "clef-decision")
    attrs = call["attrs"]
    assert call["parent"] == intent["id"], "the model call nests under its classifier's span"
    assert attrs["langfuse.observation.type"] == "generation"
    assert attrs["langfuse.observation.model.name"] == "clef-flash"
    sent = json.loads(attrs["langfuse.observation.input"])
    assert sent["state"]["question"] == "How much damage does Fireball do?" and "criteria" in sent["questions"]["topic"]
    output = json.loads(attrs["langfuse.observation.output"])
    assert output["choice"] == "spell" and list(output["probabilities"]) == ["spell", "class"], "most likely first"
    assert json.loads(attrs["langfuse.observation.usage_details"]) == {"input": 240, "output": 12}
    cost = json.loads(attrs["langfuse.observation.cost_details"])
    assert cost["total"] == pytest.approx(240 * 3455 / 1e6 * 0.011 / 1000)
    assert attrs["langfuse.observation.metadata.neurons"] == "0.83"
    assert attrs["langfuse.observation.metadata.neurons_today"] == "0.8"
    assert attrs["langfuse.observation.metadata.daily_neuron_budget"] == "9000"


def test_budget_skip_is_a_warning_without_a_model_call(langfuse):
    client, _ = _client(None)
    engine = get_engine()
    clef = system_one(lambda request: pytest.fail("must not be called"), budget=DailyBudget(engine, limit=0))
    client.app.state.intents = IntentRunner([clef], active="clef", engine=engine)
    client.post("/ask", json={"question": "How much damage does Fireball do?"})
    spans = _spans(langfuse, client)

    intent = next(s for s in spans if s["name"] == "intent-clef")
    assert intent["attrs"]["langfuse.observation.level"] == "WARNING"
    assert "neurons are used up" in intent["attrs"]["langfuse.observation.status_message"]
    assert not any(s["name"] == "clef-decision" for s in spans)
