#!/usr/bin/env python3
"""Score an InferenceX DB dump and print TIDE headline + breakdown for both
decode and prefill phases.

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
from tide.score import Phase, REGIME_LABELS, TideResult, compute_tide


def _guess_snapshot_label(dump_dir: Path) -> str:
    """Pull a YYYY-MM-DD date from the dump dir name, if present."""
    m = re.search(r"\d{4}-\d{2}-\d{2}", dump_dir.name)
    return m.group(0) if m else ""


def _print_phase(result: TideResult, hardware: str, n_models: int, model_cell_counts: dict) -> None:
    phase_label = result.phase.value.capitalize()
    print()
    print(f"TIDE {phase_label}: {hardware}")
    print("=" * 60)
    print(
        f"Coverage: {result.cells_used} cells, "
        f"{len(result.per_model_scores)} models "
        f"(excluded {result.cells_excluded} cells below floor {result.broken_floor:g})"
    )
    print()
    print(f"  HEADLINE: {result.headline:,.0f}")
    print()
    print("Regime breakdown (geomean across models):")
    for i, label in enumerate(REGIME_LABELS):
        s = result.regime_scores.get(i)
        if s is not None:
            print(f"  {label:<40} {s:>14,.0f}")
        else:
            print(f"  {label:<40} {'(no data)':>14}")
    print()
    print("Per-model breakdown:")
    sorted_models = sorted(result.per_model_scores.items(), key=lambda x: -x[1])
    for m, s in sorted_models:
        cell_count = model_cell_counts.get(m, 0)
        print(f"  {m:<14} {s:>16,.0f}  ({cell_count} cells)")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Compute TIDE scores (decode + prefill) from an InferenceX DB dump."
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
        help="Exclude points where phase product < this value (default 5.0). "
             "Applied separately to decode and prefill.",
    )
    p.add_argument(
        "--phase",
        choices=["both", "decode", "prefill"],
        default="both",
        help="Which phase(s) to score (default: both)",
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

    model_cell_counts = {}
    for cell in measurements:
        model_cell_counts[cell.model] = model_cell_counts.get(cell.model, 0) + 1

    decode_result = None
    prefill_result = None
    if args.phase in ("both", "decode"):
        decode_result = compute_tide(measurements, phase=Phase.DECODE,
                                     broken_floor=args.broken_floor)
        _print_phase(decode_result, args.hardware, len(model_cell_counts), model_cell_counts)
    if args.phase in ("both", "prefill"):
        prefill_result = compute_tide(measurements, phase=Phase.PREFILL,
                                      broken_floor=args.broken_floor)
        _print_phase(prefill_result, args.hardware, len(model_cell_counts), model_cell_counts)

    print()

    if args.pdf is not None:
        from tide.report import render_pdf

        snapshot_label = _guess_snapshot_label(args.dump_dir)
        render_pdf(
            decode_result,
            prefill_result,
            args.pdf,
            hardware=args.hardware,
            snapshot_label=snapshot_label,
        )
        print(f"Wrote PDF report to {args.pdf}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
