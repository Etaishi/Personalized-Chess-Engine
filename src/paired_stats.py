"""Paired statistics over a kNN-router CSV (rep = irl).

- Adaptive delta of the IRL representation vs ALLIE (one-sample t-test, 95% CI, Cohen's d,
  positive count).

Usage: python -m src.paired_stats [csv]

The CSV is the merged table the retrieval stage produces
(``results/retrieval_irl/knn_irl.csv``); with no argument that path is used.
"""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

from . import paths


def stats(deltas):
    n = len(deltas)
    m = sum(deltas) / n if n else 0.0
    var = sum((d - m) ** 2 for d in deltas) / (n - 1) if n > 1 else 0.0
    sd = math.sqrt(var); se = sd / math.sqrt(n) if n else 0.0
    return dict(n=n, mean=m, med=sorted(deltas)[n // 2] if n else 0, sd=sd, se=se,
                t=(m / se if se else float("inf")), d=(m / sd if sd else float("inf")),
                pos=sum(1 for x in deltas if x > 0), ci=(m - 1.96 * se, m + 1.96 * se))


def build_parser():
    ap = argparse.ArgumentParser(
        prog="python -m src.paired_stats",
        description="Paired statistics over the merged kNN-router CSV.",
    )
    ap.add_argument(
        "csv",
        nargs="?",
        default=None,
        help="merged router CSV (default: results/retrieval_irl/knn_irl.csv)",
    )
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    path = Path(args.csv) if args.csv else paths.retrieval_csv()
    if not path.exists():
        print(f"CSV not found: {path}")
        print("Build it with the retrieval stage (it merges the per-player CSVs into "
              "results/retrieval_irl/knn_irl.csv).")
        return 1
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        print("No data.")
        return 0
    by_rep = defaultdict(list)
    for r in rows:
        by_rep[r.get("rep", "?")].append(r)

    for rep in sorted(by_rep):
        rs = by_rep[rep]
        deltas = [float(r["adaptive_delta"]) for r in rs]
        s = stats(deltas)
        print(f"\n=== {rep.upper()} representation (adaptive lambda) vs ALLIE -- paired (n={s['n']}) ===")
        print(f"  mean={s['mean']:+.3f}pp  median={s['med']:+.3f}  std={s['sd']:.3f}")
        print(f"  95% CI=[{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]  t={s['t']:.2f}  Cohen d={s['d']:.2f}")
        print(f"  positive={s['pos']}/{s['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
