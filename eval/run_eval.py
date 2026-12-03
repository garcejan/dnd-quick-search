"""Retrieval eval: hit@1, hit@5 and MRR per search mode, at page level.

    uv run python eval/run_eval.py                 # all modes
    uv run python eval/run_eval.py --modes hybrid --min-hit5 0.85   # exit 1 if below target

Needs a filled index (`dnd ingest run`) and, for vector/hybrid, the embedding API.
"""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

from dnd_search.config import get_settings
from dnd_search.ingest.embed import get_embedder
from dnd_search.retrieval.hybrid import search

GOLDEN = Path(__file__).parent / "golden.jsonl"


class CachedEmbedder:
    """Embed each question once, even when several modes use it."""

    def __init__(self, inner):
        self.inner = inner
        self.model_name = inner.model_name
        self.embed_query = lru_cache(maxsize=None)(inner.embed_query)


def page_ranking(question: str, mode: str, embedder, settings, k: int = 20) -> list[str]:
    hits = search(question, settings=settings, embedder=embedder if mode != "fts" else None, mode=mode, k=k)
    slugs: list[str] = []
    for h in hits:
        slug = h.page_url.rsplit("/", 1)[-1]
        if slug not in slugs:
            slugs.append(slug)
    return slugs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["fts", "vector", "hybrid"])
    parser.add_argument("--min-hit5", type=float, default=None, help="fail if hybrid hit@5 is below this")
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    embedder = CachedEmbedder(get_embedder(settings))
    cases = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    results: dict[str, dict[str, float]] = {}
    for mode in args.modes:
        hit1 = hit5 = rr = 0.0
        misses = []
        for case in cases:
            ranking = page_ranking(case["question"], mode, embedder, settings)
            rank = next((i for i, slug in enumerate(ranking, 1) if slug in case["expected"]), None)
            hit1 += rank == 1
            hit5 += rank is not None and rank <= 5
            rr += 1 / rank if rank else 0
            if not rank or rank > 5:
                misses.append((case["question"], case["expected"], ranking[:5]))
        n = len(cases)
        results[mode] = {"hit@1": hit1 / n, "hit@5": hit5 / n, "mrr": rr / n}
        if args.show_misses:
            print(f"\n{mode} misses:")
            for q, expected, got in misses:
                print(f"  - {q}\n      expected {expected}\n      got      {got}")

    print(f"\n{'mode':<8} {'hit@1':>6} {'hit@5':>6} {'mrr':>6}   ({len(cases)} questions)")
    for mode, r in results.items():
        print(f"{mode:<8} {r['hit@1']:>6.2f} {r['hit@5']:>6.2f} {r['mrr']:>6.2f}")
    if args.min_hit5 is not None and results.get("hybrid", {}).get("hit@5", 0) < args.min_hit5:
        print(f"hybrid hit@5 is below {args.min_hit5}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
