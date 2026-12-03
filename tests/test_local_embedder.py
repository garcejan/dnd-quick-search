"""Checks the real local model. Skipped unless it's already in the Hugging Face cache (CI doesn't
download the ~440 MB model)."""

from pathlib import Path

import numpy as np
import pytest

from dnd_search.config import Settings

MODEL = "BAAI/bge-base-en-v1.5"
CACHED = (Path.home() / ".cache/huggingface/hub" / f"models--{MODEL.replace('/', '--')}").exists()

pytestmark = pytest.mark.skipif(not CACHED, reason=f"{MODEL} not downloaded")


def test_local_embedder_matches_meaning():
    from dnd_search.ingest.embed import LocalEmbedder

    embedder = LocalEmbedder(Settings(embed_provider="local", local_embed_model=MODEL))
    assert embedder.model_name == f"local:{MODEL}@768"
    docs = embedder.embed_documents(
        [
            "Counterspell: you attempt to interrupt a creature in the process of casting a spell.",
            "Bag of Holding: this bag has an interior space larger than its outside dimensions.",
        ]
    )
    query = np.array(embedder.embed_query("how do I stop an enemy from casting a spell"))
    sims = [float(query @ np.array(d)) for d in docs]
    assert sims[0] > sims[1]
    assert abs(np.linalg.norm(query) - 1) < 1e-3


def test_dimension_mismatch_is_reported():
    from dnd_search.ingest.embed import LocalEmbedder

    with pytest.raises(RuntimeError, match="vector\\(384\\)"):
        LocalEmbedder(Settings(embed_provider="local", local_embed_model=MODEL, embed_dim=384))
