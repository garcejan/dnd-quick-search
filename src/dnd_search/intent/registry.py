"""Runs the configured classifiers next to each question and saves what they say (PLAN.md §14.3, phase 1).

    start(question)            → futures, submitted to a small thread pool as soon as the question arrives
    record(query_id, futures)  → once the query_log row exists, each result is saved when it is ready

Nothing here waits for a classifier: the answer never gets slower, and a failing classifier only produces a
row with primary_category 'unknown' and an error. One classifier (INTENT_ACTIVE) is marked active; the others
run in shadow mode so new ones can be compared on real traffic.
"""

import contextlib
import logging
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Protocol

from sqlalchemy import text
from sqlalchemy.engine import Engine

from dnd_search.config import Settings
from dnd_search.intent.schema import ClassifierResult

log = logging.getLogger(__name__)


class Classifier(Protocol):
    name: str
    version: str

    def run(self, question: str) -> ClassifierResult: ...


def build_classifiers(settings: Settings, engine: Engine) -> list[Classifier]:
    """The classifiers named in INTENT_CLASSIFIERS. One that cannot start is skipped with a warning."""
    from dnd_search.intent.budget import DailyBudget
    from dnd_search.intent.rules import RulesClassifier
    from dnd_search.intent.system_one import SystemOneClassifier

    rules = RulesClassifier(engine)  # its title index also finds the names a decision model gets as hints
    entities = rules.entities

    classifiers: list[Classifier] = []
    for name in [n.strip() for n in settings.intent_classifiers.split(",") if n.strip()]:
        try:
            if name == "rules":
                classifiers.append(rules)
            elif name == "clef":
                budget = DailyBudget(engine, settings.intent_clef_daily_neurons)
                classifiers.append(SystemOneClassifier.clef(settings, entities, budget))
            elif name == "jev":
                classifiers.append(SystemOneClassifier.jev(settings, entities))
            else:
                log.warning("unknown classifier %r in INTENT_CLASSIFIERS; skipped", name)
        except Exception:
            log.exception("classifier %r could not start; skipped", name)
    return classifiers


class IntentRunner:
    def __init__(self, classifiers: list[Classifier], active: str, engine: Engine, max_workers: int = 4):
        self.classifiers = classifiers
        self.active = active
        self._engine = engine
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="intent")
        self._pending: set[Future] = set()
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings, engine: Engine) -> IntentRunner:
        classifiers = build_classifiers(settings, engine)
        active = settings.intent_active
        names = [c.name for c in classifiers]
        if classifiers and active not in names:
            log.warning("active classifier %r did not start; using %r", active, names[0])
            active = names[0]
        return cls(classifiers, active, engine)

    def start(self, question: str, trace=None) -> list[Future[ClassifierResult]]:
        """Submit every classifier. With an `observability.AskTrace`, each gets its own span in the trace, opened
        now so its timing is real and ended by `record`'s on_result once the label is ready. A classifier that
        calls a model (`traced = True`) gets that span as `trace_parent` and records the call as a generation."""
        futures = []
        for clf in self.classifiers:
            parent = trace.start_intent(clf.name, question) if trace is not None else None
            try:
                futures.append(self._pool.submit(self._run, clf, question, parent))
            except RuntimeError:  # pool shut down (process exiting)
                break
        return futures

    def _run(self, clf: Classifier, question: str, parent=None) -> ClassifierResult:
        try:
            if parent is not None and getattr(clf, "traced", False):
                result = clf.run(question, trace_parent=parent)  # type: ignore[call-arg]
            else:
                result = clf.run(question)
        except Exception as exc:  # run() should not raise, but a bug must not lose the row
            result = ClassifierResult(clf.name, clf.version, None, 0, f"{type(exc).__name__}: {exc}"[:300])
        result.is_active = clf.name == self.active
        return result

    def record(self, query_id, futures: list[Future[ClassifierResult]], on_result=None) -> None:
        """Save each result once it is ready. `on_result(result)` also runs (e.g. to add it to the trace)."""
        for fut in futures:
            with self._lock:
                self._pending.add(fut)
            fut.add_done_callback(lambda f: self._save(query_id, f, on_result))

    def _save(self, query_id, fut: Future[ClassifierResult], on_result) -> None:
        try:
            result = fut.result()
            save_result(self._engine, query_id, result)
            if on_result is not None:
                on_result(result)
        except Exception:
            log.exception("could not save a query classification")
        finally:
            with self._lock:
                self._pending.discard(fut)

    def wait(self, timeout: float = 30) -> None:
        """Block until every recorded result is saved (tests, the CLI and shutdown)."""
        with self._lock:
            pending = list(self._pending)
        for fut in pending:
            with contextlib.suppress(Exception):
                fut.result(timeout=timeout)
        # The done-callbacks run right after the result is set; give them a moment to finish writing.
        for _ in range(100):
            with self._lock:
                if not self._pending:
                    return
            threading.Event().wait(0.01)

    def shutdown(self) -> None:
        self.wait()
        self._pool.shutdown(wait=True, cancel_futures=True)


def save_result(engine: Engine, query_id, result: ClassifierResult) -> None:
    intent = result.intent
    with engine.begin() as conn:
        conn.execute(
            text(
                """INSERT INTO query_classifications (query_id, classifier, classifier_version, is_active,
                     primary_category, secondary_categories, entities, confidence, latency_ms, error)
                   VALUES (:qid, :clf, :ver, :active, :primary, :secondary, :entities, :conf, :latency, :error)
                   ON CONFLICT (query_id, classifier, classifier_version) DO NOTHING"""
            ),
            {
                "qid": query_id,
                "clf": result.classifier,
                "ver": result.version,
                "active": result.is_active,
                "primary": result.primary,
                "secondary": list(intent.secondary) if intent else [],
                "entities": list(intent.entities) if intent else [],
                "conf": intent.confidence if intent else None,
                "latency": result.latency_ms,
                "error": result.error,
            },
        )
