#!/usr/bin/env python3
"""Compare two InferenceX DB dumps. Reports TIDE improvement ratio for both
decode and prefill phases.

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
from tide.score import (
    Phase,
    REGIME_LABELS,
    TideResult,
    compute_tide,
    intersect_measurements,
)


def _print_phase_diff(phase: Phase, old: TideResult, new: TideResult) -> None:
    phase_label = phase.value.capitalize()
    ratio = new.headline / old.headline
    arrow = "↑" if ratio >= 1 else "↓"
    print()
    print(f"TIDE {phase_label}")
    print("-" * 60)
    print(f"  Old headline: {old.headline:>14,.0f}")
    print(f"  New headline: {new.headline:>14,.0f}")
    print(f"  Ratio:        {ratio:>14.3f}x  {arrow}")
    print()
    print("Per-regime ratios:")
    for i, label in enumerate(REGIME_LABELS):
        o = old.regime_scores.get(i)
        n = new.regime_scores.get(i)
        if o is not None and n is not None:
            r = n / o
            print(f"  {label:<40} {o:>12,.0f} → {n:>12,.0f}  ({r:.3f}x)")
        elif n is not None:
            print(f"  {label:<40} {'(new only)':>12}")
        elif o is not None:
            print(f"  {label:<40} {'(removed)':>12}")
    print()
    print("Per-model ratios:")
    common_models = set(old.per_model_scores) & set(new.per_model_scores)
    sorted_models = sorted(
        common_models,
        key=lambda m: new.per_model_scores[m] / old.per_model_scores[m],
    )
    for m in sorted_models:
        o = old.per_model_scores[m]
        n = new.per_model_scores[m]
        r = n / o
        print(f"  {m:<14} {o:>12,.0f} → {n:>12,.0f}  ({r:.3f}x)")
    for m in set(new.per_model_scores) - common_models:
        print(f"  {m:<14} (new only)")
    for m in set(old.per_model_scores) - common_models:
        print(f"  {m:<14} (removed)")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compare TIDE scores (decode + prefill) across two InferenceX DB dumps."
    )
    p.add_argument("old_dump", type=Path)
    p.add_argument("new_dump", type=Path)
    p.add_argument("--hardware", required=True)
    p.add_argument("--broken-floor", type=float, default=5.0)
    p.add_argument("--phase", choices=["both", "decode", "prefill"], default="both")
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

    old_i, new_i = intersect_measurements(old_raw, new_raw)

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

    phases: list[Phase] = []
    if args.phase in ("both", "decode"):
        phases.append(Phase.DECODE)
    if args.phase in ("both", "prefill"):
        phases.append(Phase.PREFILL)

    for phase in phases:
        old_r = compute_tide(old_i, phase=phase, broken_floor=args.broken_floor)
        new_r = compute_tide(new_i, phase=phase, broken_floor=args.broken_floor)
        _print_phase_diff(phase, old_r, new_r)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
