"""Query-classifier eval (PLAN.md §14.5): accuracy, macro-F1, per-label recall, the most common confusions,
latency and tokens, per classifier, on eval/intent_golden.jsonl (hand-labeled questions).

    uv run python eval/run_intent_eval.py                       # rules + clef
    uv run python eval/run_intent_eval.py -c rules --show-misses
    uv run python eval/run_intent_eval.py -c clef --usd-in 0.038   # add cost per 1k questions ($/1M input tokens)

The rules classifier needs the page titles in the database (`dnd ingest import`). `clef` needs
CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN, `jev` needs TYPESAFE_API_KEY; hosted classifiers are paced to
--rpm requests a minute (Workers AI allows 500 for the System One models).
"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

from dnd_search.config import get_settings
from dnd_search.db.session import get_engine
from dnd_search.intent.registry import build_classifiers
from dnd_search.intent.schema import LABELS

GOLDEN = Path(__file__).parent / "intent_golden.jsonl"


def macro_f1(pairs: list[tuple[str, str]]) -> tuple[float, dict[str, float]]:
    f1s, recall = [], {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in pairs)
        fp = sum(g != label and p == label for g, p in pairs)
        fn = sum(g == label and p != label for g, p in pairs)
        if tp + fn == 0:
            continue
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall[label] = tp / (tp + fn)
        f1s.append(2 * precision * recall[label] / (precision + recall[label]) if precision + recall[label] else 0.0)
    return statistics.mean(f1s), recall


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--classifier", action="append", help="default: rules and clef")
    parser.add_argument("--rpm", type=float, default=300, help="max requests per minute to a hosted classifier")
    parser.add_argument("--usd-in", type=float, help="price per 1M input tokens, for the cost estimate")
    parser.add_argument("--usd-out", type=float, default=0.0, help="price per 1M output tokens (decision models: 0)")
    parser.add_argument("--show-misses", action="store_true")
    parser.add_argument("--min-accuracy", type=float, help="exit 1 if any classifier is below this")
    args = parser.parse_args()

    settings = get_settings().model_copy(update={"intent_classifiers": ",".join(args.classifier or ["rules", "clef"])})
    cases = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    classifiers = build_classifiers(settings, get_engine())
    if not classifiers:
        print("no classifier could start", file=sys.stderr)
        return 1

    ok = True
    for clf in classifiers:
        hosted = clf.name != "rules"
        if clf.name == "rules":
            clf.run("warm up the title index")
        pairs, latencies, misses, errors = [], [], [], 0
        tokens_in = tokens_out = 0
        last = 0.0
        for case in cases:
            if hosted:  # stay under the per-minute quota
                time.sleep(max(0.0, 60 / args.rpm - (time.monotonic() - last)))
                last = time.monotonic()
            result = clf.run(case["question"])
            errors += result.error is not None
            pairs.append((case["primary"], result.primary))
            latencies.append(result.latency_ms)
            tokens_in += result.usage.get("input_tokens", 0)
            tokens_out += result.usage.get("output_tokens", 0)
            if result.primary != case["primary"]:
                misses.append((case["question"], case["primary"], result.primary, result.error))

        accuracy = sum(g == p for g, p in pairs) / len(pairs)
        f1, recall = macro_f1(pairs)
        lat = sorted(latencies)
        print(f"\n== {clf.name}  ({clf.version}), {len(cases)} questions")
        print(f"accuracy {accuracy:.3f}   macro-F1 {f1:.3f}   errors {errors}")
        print(f"latency p50 {lat[len(lat) // 2]} ms   p95 {lat[int(len(lat) * 0.95) - 1]} ms")
        if tokens_in:
            per_q = (tokens_in / len(cases), tokens_out / len(cases))
            line = f"tokens per question: {per_q[0]:.0f} in, {per_q[1]:.0f} out"
            if args.usd_in is not None:
                cost = (per_q[0] * args.usd_in + per_q[1] * args.usd_out) / 1e6 * 1000
                line += f"   ≈ ${cost:.3f} per 1k questions"
            print(line)
        print("recall per label: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(recall.items(), key=lambda x: x[1])))
        confusions = Counter((g, p) for g, p in pairs if g != p).most_common(6)
        if confusions:
            pairs_text = ", ".join(f"{g}→{p} ×{n}" for (g, p), n in confusions)
            print(f"most common confusions (expected → predicted): {pairs_text}")
        if args.show_misses:
            for q, g, p, err in misses:
                print(f"  ✗ {g:<18} → {p:<18} {q}" + (f"   [{err[:80]}]" if err else ""))
        if args.min_accuracy is not None and accuracy < args.min_accuracy:
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
