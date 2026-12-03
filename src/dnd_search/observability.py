"""Langfuse tracing for LangChain runs. Turned on only when the Langfuse keys are set."""

import logging
import os
from functools import lru_cache

from langchain_core.callbacks import BaseCallbackHandler

log = logging.getLogger(__name__)


@lru_cache
def _handler() -> BaseCallbackHandler | None:
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception:  # tracing must never break answering
        log.exception("could not start Langfuse; continuing without tracing")
        return None


def get_callbacks() -> list[BaseCallbackHandler]:
    handler = _handler()
    return [handler] if handler else []
