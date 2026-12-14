"""Langfuse tracing. On only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set; a no-op otherwise.

One web question is one trace, and its trace id is the query_log id (`query_id.hex`), so a trace, its log row
and its 👍/👎 score can be joined:

    dnd-ask (span: question, filters → answer, outcome)
      ├─ intent-rules (span: → label; opened with the question, ended when the label is ready)
      ├─ intent-clef (span: question → label)
      │    └─ clef-decision (generation: request → probabilities; input tokens, neurons, cost, daily budget)
      ├─ dnd-retrieve (retriever: query → ranked chunks with scores)
      └─ dnd-generate (chain → ChatGoogleGenerativeAI generation: prompt, tokens, cost, latency)

Everything is passed explicitly (trace id, parent span id) instead of through the OpenTelemetry context,
because a streamed answer runs step by step in a thread pool, where a context opened in one step is gone in
the next. Tracing must never break answering: every Langfuse call here swallows and logs its errors.
"""

import logging
import threading
import uuid
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from dnd_search.config import get_settings

log = logging.getLogger(__name__)

FEEDBACK_SCORE = "user_feedback"

_lock = threading.Lock()
_client: Any | None = None
_client_key: tuple[str, str] | None = None


def get_client() -> Any | None:
    """The Langfuse client, or None when tracing is off or could not start.

    Built from Settings (so keys in .env work for `uv run dnd ...`, not only exported environment variables)
    and rebuilt if the keys or URL change.
    """
    global _client, _client_key
    settings = get_settings()
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return None
    key = (settings.langfuse_public_key, settings.langfuse_base_url)
    with _lock:
        if _client_key == key:
            return _client
        _client_key = key
        try:
            from langfuse import Langfuse

            _client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key.get_secret_value(),
                base_url=settings.langfuse_base_url,
                environment=settings.env,
                sample_rate=settings.langfuse_sample_rate,
            )
        except Exception:
            log.exception("could not start Langfuse; continuing without tracing")
            _client = None
        return _client


def enabled() -> bool:
    return get_client() is not None


def shutdown() -> None:
    """Flush and drop the client (tests, and settings that change at runtime)."""
    global _client, _client_key
    with _lock:
        client, _client, _client_key = _client, None, None
    if client is not None:
        try:
            client.shutdown()
        except Exception:
            log.exception("could not shut down Langfuse")


class ModelCall:
    """One model call recorded as a Langfuse generation; every method is a no-op when tracing is off."""

    def __init__(self, observation: Any | None = None):
        self._obs = observation

    def end(
        self,
        *,
        output: Any = None,
        usage_details: dict[str, int] | None = None,
        cost_details: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
        error: str | None = None,
        level: str | None = None,
    ) -> None:
        if self._obs is None:
            return
        fields = {
            "output": output,
            "usage_details": usage_details,
            "cost_details": cost_details,
            "metadata": metadata,
            "level": level or ("ERROR" if error else None),
            "status_message": error,
        }
        try:
            self._obs.update(**{k: v for k, v in fields.items() if v is not None})
            self._obs.end()
        except Exception:
            log.exception("could not end a Langfuse generation")
        finally:
            self._obs = None


class TraceParent:
    """A place in a trace (trace id + parent span) where code without LangChain records its own model calls."""

    def __init__(self, trace_id: str, parent_span_id: str, session_id: str | None = None):
        self.trace_id = trace_id
        self.parent_span_id = parent_span_id
        self.session_id = session_id

    def generation(
        self,
        name: str,
        *,
        model: str,
        input: Any,
        model_parameters: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ModelCall:
        client = get_client()
        if client is None:
            return ModelCall()
        try:
            from langfuse import propagate_attributes

            with propagate_attributes(session_id=self.session_id):
                obs = client.start_observation(
                    trace_context={"trace_id": self.trace_id, "parent_span_id": self.parent_span_id},
                    name=name,
                    as_type="generation",
                    model=model,
                    input=input,
                    model_parameters=model_parameters,
                    metadata=metadata,
                )
            return ModelCall(obs)
        except Exception:
            log.exception("could not start a Langfuse generation")
            return ModelCall()


def get_callbacks(trace_context: dict[str, str] | None = None) -> list[BaseCallbackHandler]:
    """LangChain callbacks that send a run to Langfuse, under `trace_context` if given."""
    client = get_client()
    if client is None:
        return []
    try:
        from langfuse.langchain import CallbackHandler

        public_key = get_settings().langfuse_public_key
        return [CallbackHandler(public_key=public_key, trace_context=trace_context)]  # type: ignore[arg-type]
    except Exception:
        log.exception("could not create the Langfuse callback handler")
        return []


def flush() -> None:
    """Send buffered spans now (on shutdown, and at the end of CLI commands)."""
    client = get_client()
    if client is not None:
        try:
            client.flush()
        except Exception:
            log.exception("could not flush Langfuse")


def score_feedback(query_id: uuid.UUID, value: int) -> None:
    """Attach a 👍 (1) / 👎 (-1) to the question's trace."""
    client = get_client()
    if client is None:
        return
    try:
        client.create_score(name=FEEDBACK_SCORE, value=float(value), trace_id=query_id.hex, data_type="NUMERIC")
    except Exception:
        log.exception("could not send feedback to Langfuse")


class AskTrace:
    """The root span of one question's trace. All methods are no-ops when tracing is off."""

    def __init__(
        self,
        query_id: uuid.UUID,
        *,
        question: str,
        session_id: str | None = None,
        filters: dict[str, Any] | None = None,
        version: str | None = None,
    ):
        self.trace_id = query_id.hex
        self.session_id = session_id
        self._span: Any | None = None
        self.active = False  # True once a root span exists; stays True after end() (query_log.trace_id)
        self._root_id: str | None = None
        self._intent_spans: dict[str, Any] = {}  # classifier name → its open span (see start_intent)
        self._intent_lock = threading.Lock()
        client = get_client()
        if client is None:
            return
        try:
            from langfuse import propagate_attributes

            # Applied to spans created inside the block: here only the root span. LangChain runs get the
            # session id again through metadata() below.
            with propagate_attributes(session_id=session_id, trace_name="dnd-ask", version=version):
                self._span = client.start_observation(
                    trace_context={"trace_id": self.trace_id},
                    name="dnd-ask",
                    as_type="span",
                    input={"question": question, "filters": filters or {}},
                    version=version,
                )
        except Exception:
            log.exception("could not start the Langfuse trace")
        self.active = self._span is not None
        self._root_id = self._span.id if self._span is not None else None

    def callbacks(self) -> list[BaseCallbackHandler]:
        if self._span is None:
            return get_callbacks()
        return get_callbacks({"trace_id": self.trace_id, "parent_span_id": self._span.id})

    def metadata(self) -> dict[str, Any]:
        """LangChain run metadata: the Langfuse handler reads `langfuse_*` keys as trace attributes."""
        return {"langfuse_session_id": self.session_id} if self.session_id else {}

    def end(self, *, output: Any = None, metadata: dict[str, Any] | None = None, error: str | None = None) -> None:
        if self._span is None:
            return
        try:
            if error:
                self._span.update(output=output, metadata=metadata, level="ERROR", status_message=error)
            else:
                self._span.update(output=output, metadata=metadata)
            self._span.end()
        except Exception:
            log.exception("could not end the Langfuse trace")
        finally:
            self._span = None

    def start_intent(self, classifier: str, question: str) -> TraceParent | None:
        """Open the `intent-<classifier>` span when the classifier starts, so its timing is real;
        `record_intent` ends it with the label. Returns where the classifier can record its own model call
        (a generation under the span), or None when tracing is off."""
        client = get_client()
        if client is None or self._root_id is None:
            return None
        try:
            from langfuse import propagate_attributes

            with propagate_attributes(session_id=self.session_id):
                span = client.start_observation(
                    trace_context={"trace_id": self.trace_id, "parent_span_id": self._root_id},
                    name=f"intent-{classifier}",
                    as_type="span",
                    input={"question": question},
                )
        except Exception:
            log.exception("could not start the Langfuse intent span")
            return None
        with self._intent_lock:
            self._intent_spans[classifier] = span
        return TraceParent(self.trace_id, span.id, self.session_id)

    def record_intent(self, result: Any) -> None:
        """Add a query classifier's label to the trace (it may arrive after the trace's root span ended).

        Ends the classifier's `intent-<name>` span (or creates one, if start_intent did not run) with the label;
        the active classifier also tags the trace (`intent:spell`), so Langfuse can filter and count questions
        by category.
        """
        client = get_client()
        if client is None or self._root_id is None:
            return
        try:
            from langfuse import propagate_attributes

            intent = result.intent.model_dump() if result.intent is not None else None
            tags = [f"intent:{result.primary}"] if result.is_active else None
            fields: dict[str, Any] = {
                "output": intent,
                "metadata": {
                    "classifier_version": result.version,
                    "active": result.is_active,
                    "latency_ms": result.latency_ms,
                    **({"usage": result.usage} if result.usage else {}),
                },
                # A classifier that chose not to call its model (e.g. the daily budget is used up) is a warning.
                "level": None if not result.error else "WARNING" if result.skipped else "ERROR",
                "status_message": result.error,
            }
            with self._intent_lock:
                span = self._intent_spans.pop(result.classifier, None)
            if span is None:
                with propagate_attributes(tags=tags, session_id=self.session_id):
                    span = client.start_observation(
                        trace_context={"trace_id": self.trace_id, "parent_span_id": self._root_id},
                        name=f"intent-{result.classifier}",
                        as_type="span",
                        **fields,
                    )
            else:
                span.update(**{k: v for k, v in fields.items() if v is not None})
                if tags:
                    # Tags are trace attributes that the SDK only sets when a span is created (through
                    # propagate_attributes); the label is known only now, so set the same attribute directly.
                    from langfuse._client.attributes import LangfuseOtelSpanAttributes

                    span._otel_span.set_attribute(LangfuseOtelSpanAttributes.TRACE_TAGS, tags)
            span.end()
        except Exception:
            log.exception("could not add the intent to the Langfuse trace")

    def close_intents(self) -> None:
        """End intent spans whose labels will never be recorded (the question failed before logging)."""
        with self._intent_lock:
            spans, self._intent_spans = list(self._intent_spans.values()), {}
        for span in spans:
            try:
                span.update(level="WARNING", status_message="label not recorded")
                span.end()
            except Exception:
                log.exception("could not end a Langfuse intent span")
