"""Compare ranked-result confidence at shared, achievable return rates."""
import argparse
import json
import math
import sys
from pathlib import Path


def compare(rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a non-empty array of query results")
    methods = None
    seen = set()
    answerable = 0
    observations = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("query result must be an object")
        key, gold, results = (row.get(k) for k in ("id", "relevant", "methods"))
        if not isinstance(key, str) or not key.strip() or key in seen:
            raise ValueError("query IDs must be non-empty and unique")
        seen.add(key)
        if (not isinstance(gold, list)
                or any(not isinstance(path, str) or not path.strip() for path in gold)):
            raise ValueError(f"{key}: relevant must be a list of non-empty paths")
        answerable += bool(gold)
        if not isinstance(results, dict) or len(results) < 2 or any(not name.strip() for name in results):
            raise ValueError(f"{key}: expected at least two named methods")
        if methods is None:
            methods = sorted(results)
            observations = {name: [] for name in methods}
        if set(results) != set(methods):
            raise ValueError(f"{key}: inconsistent methods")
        for name, result in results.items():
            # JSON null is intentional no candidate, not a failed inference.
            if result is None:
                continue
            if not isinstance(result, dict):
                raise ValueError(f"{key}/{name}: invalid result")
            path, confidence = result.get("path"), result.get("confidence")
            if (not isinstance(path, str) or not path.strip()
                    or type(confidence) not in (int, float)
                    or (isinstance(confidence, float) and not math.isfinite(confidence))):
                raise ValueError(f"{key}/{name}: expected path and finite numeric confidence")
            observations[name].append((confidence, bool(gold), path in gold))

    def ratio(n, d):
        return n / d if d else None

    total = len(rows)
    no_gold = total - answerable
    curves = {}
    for method, items in observations.items():
        items.sort(key=lambda item: item[0], reverse=True)
        returned = answered = correct = 0

        def point(threshold):
            false_returns = returned - answered
            return {"minimum_confidence": threshold, "returned": returned,
                    "coverage": returned / total, "errors": returned - correct,
                    "risk": ratio(returned - correct, returned),
                    "answerable_coverage": ratio(answered, answerable),
                    "answerable_correct_fraction": ratio(correct, answerable),
                    "no_gold_false_returns": false_returns,
                    "no_gold_false_return_rate": ratio(false_returns, no_gold)}

        points = [point(None)]
        for index, (score, has_gold, hit) in enumerate(items):
            returned += 1
            answered += has_gold
            correct += hit
            if index + 1 == len(items) or items[index + 1][0] != score:
                points.append(point(score))
        curves[method] = points
    by_count = {method: {p["returned"]: p for p in points}
                for method, points in curves.items()}
    shared = sorted(set.intersection(*(set(points) for points in by_count.values())))
    return {"queries": total, "answerable": answerable, "no_gold": no_gold,
            "shared_return_counts": shared, "curves": curves}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="paired JSON query results")
    arg = parser.parse_args(argv)
    try:
        output = compare(json.loads(arg.results.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        print(f"selective evaluation: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
