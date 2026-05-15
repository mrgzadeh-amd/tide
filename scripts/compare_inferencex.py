#!/usr/bin/env python3
"""Compare two InferenceX DB dumps and report the TIDE improvement ratio.

Coverage is intersected on (cell, concurrency) before scoring, so the ratio
reflects per-config performance change rather than sweep matrix changes.
Coverage delta is reported separately.

Usage:
  scripts/compare_inferencex.py <old_dump> <new_dump> --hardware mi355x
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tide.inferencex import load_inferencex_dump
from tide.score import REGIME_LABELS, compute_tide, intersect_measurements


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compare TIDE scores across two InferenceX DB dumps."
    )
    p.add_argument("old_dump", type=Path)
    p.add_argument("new_dump", type=Path)
    p.add_argument("--hardware", required=True)
    p.add_argument("--broken-floor", type=float, default=5.0)
    p.add_argument("--include-multinode", action="store_true")
    p.add_argument("--include-disagg", action="store_true")
    args = p.parse_args()

    kw = dict(
        include_multinode=args.include_multinode,
        include_disagg=args.include_disagg,
    )
    old_raw = load_inferencex_dump(args.old_dump, args.hardware, **kw)
    new_raw = load_inferencex_dump(args.new_dump, args.hardware, **kw)

    # Coverage delta on raw data (before intersection)
    old_cells = set(old_raw)
    new_cells = set(new_raw)
    added = new_cells - old_cells
    removed = old_cells - new_cells
    common = old_cells & new_cells

    old_concs = {(c, p.concurrency) for c, pts in old_raw.items() for p in pts}
    new_concs = {(c, p.concurrency) for c, pts in new_raw.items() for p in pts}
    common_concs = old_concs & new_concs

    # Intersect on (cell, concurrency)
    old_i, new_i = intersect_measurements(old_raw, new_raw)

    old_score = compute_tide(old_i, broken_floor=args.broken_floor)
    new_score = compute_tide(new_i, broken_floor=args.broken_floor)

    ratio = new_score.headline / old_score.headline

    print()
    print(f"TIDE Improvement: {args.hardware}")
    print("=" * 60)
    print(f"Old dump: {args.old_dump}")
    print(f"New dump: {args.new_dump}")
    print()
    print("Coverage:")
    print(f"  Cells: old={len(old_cells)}, new={len(new_cells)}, "
          f"common={len(common)}, added={len(added)}, removed={len(removed)}")
    print(f"  (cell, conc) points: old={len(old_concs)}, new={len(new_concs)}, "
          f"intersected={len(common_concs)}")
    print(f"  Cells scored after broken_floor: old={old_score.cells_used}, new={new_score.cells_used}")
    print()
    print("Score (on intersected coverage):")
    print(f"  Old headline: {old_score.headline:>12,.0f}")
    print(f"  New headline: {new_score.headline:>12,.0f}")
    arrow = "↑" if ratio >= 1 else "↓"
    print(f"  Ratio:        {ratio:>12.3f}x  {arrow}")
    print()
    print("Per-regime ratios (geomean across models):")
    for i, label in enumerate(REGIME_LABELS):
        o = old_score.regime_scores.get(i)
        n = new_score.regime_scores.get(i)
        if o is not None and n is not None:
            r = n / o
            print(f"  {label:<40} {o:>10,.0f} → {n:>10,.0f}  ({r:.3f}x)")
        elif n is not None:
            print(f"  {label:<40} {'(new only)':>10}")
        elif o is not None:
            print(f"  {label:<40} {'(removed)':>10}")
        else:
            print(f"  {label:<40} {'(no data)':>10}")
    print()
    print("Per-model ratios:")
    common_models = set(old_score.per_model_scores) & set(new_score.per_model_scores)
    sorted_models = sorted(
        common_models,
        key=lambda m: new_score.per_model_scores[m] / old_score.per_model_scores[m],
    )
    for m in sorted_models:
        o = old_score.per_model_scores[m]
        n = new_score.per_model_scores[m]
        r = n / o
        print(f"  {m:<14} {o:>10,.0f} → {n:>10,.0f}  ({r:.3f}x)")
    for m in set(new_score.per_model_scores) - common_models:
        print(f"  {m:<14} (new only)")
    for m in set(old_score.per_model_scores) - common_models:
        print(f"  {m:<14} (removed)")
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
