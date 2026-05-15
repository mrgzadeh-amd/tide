#!/usr/bin/env python3
"""Score an InferenceX DB dump and print the TIDE headline + breakdown.

Usage:
  scripts/score_inferencex.py <dump_dir> --hardware mi355x
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tide.inferencex import load_inferencex_dump
from tide.score import REGIME_LABELS, compute_tide


def _guess_snapshot_label(dump_dir: Path) -> str:
    """Pull a YYYY-MM-DD date from the dump dir name, if present."""
    m = re.search(r"\d{4}-\d{2}-\d{2}", dump_dir.name)
    return m.group(0) if m else ""


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compute the TIDE score from an InferenceX DB dump."
    )
    p.add_argument(
        "dump_dir",
        type=Path,
        help="Path to extracted InferenceX dump (contains configs.json + benchmark_results.json)",
    )
    p.add_argument(
        "--hardware",
        required=True,
        help="Hardware tag to filter on (e.g. mi355x, b200, h200, mi300x)",
    )
    p.add_argument(
        "--broken-floor",
        type=float,
        default=5.0,
        help="Exclude points where T/G * intvty < this (default 5.0)",
    )
    p.add_argument(
        "--include-multinode",
        action="store_true",
        help="Include multinode configs (default: single-node only)",
    )
    p.add_argument(
        "--include-disagg",
        action="store_true",
        help="Include disaggregated prefill/decode (default: colocated only)",
    )
    p.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="If set, also write a multi-page PDF report to this path",
    )
    args = p.parse_args()

    measurements = load_inferencex_dump(
        args.dump_dir,
        args.hardware,
        include_multinode=args.include_multinode,
        include_disagg=args.include_disagg,
    )

    result = compute_tide(measurements, broken_floor=args.broken_floor)

    print()
    print(f"TIDE Score: {args.hardware}")
    print("=" * 60)
    print(
        f"Coverage: {result.cells_used} cells, "
        f"{len(result.per_model_scores)} models "
        f"(excluded {result.cells_excluded} cells below floor)"
    )
    print()
    print(f"  HEADLINE: {result.headline:,.0f}")
    print()
    print("Regime breakdown (geomean across models):")
    for i, label in enumerate(REGIME_LABELS):
        s = result.regime_scores.get(i)
        if s is not None:
            print(f"  {label:<40} {s:>10,.0f}")
        else:
            print(f"  {label:<40} {'(no data)':>10}")
    print()
    print("Per-model breakdown:")
    sorted_models = sorted(result.per_model_scores.items(), key=lambda x: -x[1])
    for m, s in sorted_models:
        cell_count = sum(
            1 for c in measurements if c.model == m
        )
        print(f"  {m:<14} {s:>14,.0f}  ({cell_count} cells)")
    print()

    if args.pdf is not None:
        from tide.report import render_pdf

        snapshot_label = _guess_snapshot_label(args.dump_dir)
        render_pdf(
            result,
            args.pdf,
            hardware=args.hardware,
            snapshot_label=snapshot_label,
        )
        print(f"Wrote PDF report to {args.pdf}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
