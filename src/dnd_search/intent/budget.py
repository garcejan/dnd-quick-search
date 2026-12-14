"""A daily budget for hosted inference with a free allowance: the stopper in front of Cloudflare Workers AI.

Workers AI gives every account 10,000 neurons a day for free and resets at 00:00 UTC. On the Workers Free plan
calls past that fail (HTTP 429, code 3036); on Workers Paid they are billed ($0.011 per 1,000 neurons) with no
built-in cap. So the app keeps its own count in `inference_usage` and stops calling before the free allocation
is gone:

    allows()            → False once today's neurons reach INTENT_CLEF_DAILY_NEURONS, or Cloudflare said 3036
    add(tokens, neurons) after each call (neurons estimated from the input tokens and the model's price)
    mark_exhausted()    when Cloudflare reports the allocation used up (other usage on the account counts too)

The count lives in Postgres, so it is shared by every API process and the CLI and survives restarts. Calls
that run at the same moment can overshoot the budget by a few questions; the default leaves 1,000 neurons of
headroom for that and for anything else on the account.
"""

import logging
import threading
from dataclasses import dataclass
from datetime import UTC, date, datetime

from sqlalchemy import text
from sqlalchemy.engine import Engine

log = logging.getLogger(__name__)

CLOUDFLARE = "cloudflare-workers-ai"


def utc_today() -> date:
    return datetime.now(UTC).date()


@dataclass
class DayUsage:
    day: date
    calls: int = 0
    input_tokens: int = 0
    neurons: float = 0.0
    skipped: int = 0
    exhausted_at: datetime | None = None


class DailyBudget:
    def __init__(self, engine: Engine, limit: float | None, provider: str = CLOUDFLARE):
        self._engine = engine
        self.limit = limit  # None: count, but never stop
        self.provider = provider
        self._warned: date | None = None
        self._lock = threading.Lock()

    def usage(self, day: date | None = None) -> DayUsage:
        day = day or utc_today()
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """SELECT calls, input_tokens, neurons, skipped, exhausted_at FROM inference_usage
                       WHERE day = :day AND provider = :provider"""
                ),
                {"day": day, "provider": self.provider},
            ).first()
        return DayUsage(day, *row) if row else DayUsage(day)

    def allows(self) -> bool:
        """Whether another call fits today. Counts the refusal when it does not."""
        today = self.usage()
        over = today.exhausted_at is not None or (self.limit is not None and today.neurons >= self.limit)
        if over:
            self._upsert(skipped=1)
            with self._lock:
                first = self._warned != today.day
                self._warned = today.day
            if first:
                log.warning(
                    "%s daily budget used up (%.0f of %s neurons%s); calls stop until 00:00 UTC",
                    self.provider,
                    today.neurons,
                    self.limit,
                    ", provider reported the free allocation used up" if today.exhausted_at else "",
                )
        return not over

    def add(self, input_tokens: int, neurons: float) -> DayUsage:
        return self._upsert(calls=1, input_tokens=input_tokens, neurons=neurons)

    def mark_exhausted(self) -> None:
        self._upsert(exhausted=True)

    def _upsert(self, calls=0, input_tokens=0, neurons=0.0, skipped=0, exhausted=False) -> DayUsage:
        with self._engine.begin() as conn:
            row = conn.execute(
                text(
                    """INSERT INTO inference_usage AS u (day, provider, calls, input_tokens, neurons, skipped,
                                                      exhausted_at)
                       VALUES (:day, :provider, :calls, :tokens, :neurons, :skipped,
                               CASE WHEN :exhausted THEN now() END)
                       ON CONFLICT (day, provider) DO UPDATE SET
                         calls = u.calls + EXCLUDED.calls,
                         input_tokens = u.input_tokens + EXCLUDED.input_tokens,
                         neurons = u.neurons + EXCLUDED.neurons,
                         skipped = u.skipped + EXCLUDED.skipped,
                         exhausted_at = coalesce(u.exhausted_at, EXCLUDED.exhausted_at)
                       RETURNING day, calls, input_tokens, neurons, skipped, exhausted_at"""
                ),
                {
                    "day": utc_today(),
                    "provider": self.provider,
                    "calls": calls,
                    "tokens": input_tokens,
                    "neurons": neurons,
                    "skipped": skipped,
                    "exhausted": exhausted,
                },
            ).one()
        return DayUsage(*row)
