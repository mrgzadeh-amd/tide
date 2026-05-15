#!/usr/bin/env python3
"""Compute the weighted-capped uplift between two InferenceX DB dumps.

Where `compare_inferencex.py` reports the absolute TIDE headlines for both
dumps and prints their ratio, this script reports the production-weighted,
capped, regression-aware UPLIFT directly as a single percentage. It is
designed to make low-interactivity hill-climbing (R1 spike at the cost of
R4) move the headline negative, while a genuine envelope shift moves it
positive.

Coverage is intersected on (cell, concurrency) before scoring, so the
result reflects per-config performance change rather than sweep-matrix
changes. Coverage delta is reported separately.

Usage:
  scripts/uplift_inferencex.py <baseline_dump> <candidate_dump> --hardware mi355x
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tide.inferencex import load_inferencex_dump
from tide.score import Phase, REGIME_LABELS, intersect_measurements
from tide.uplift import (
    DEFAULT_CAP_HI,
    DEFAULT_CAP_LO,
    DEFAULT_REGRESSION_THRESHOLD,
    UpliftResult,
    compute_uplift,
    compute_uplift_phase,
)


PHASE_LABELS = {Phase.PREFILL: "Prefill", Phase.DECODE: "Decode"}


def _phase_short(phase: Phase) -> str:
    return "PF" if phase is Phase.PREFILL else "DC"


def _print_result(title: str, res: UpliftResult) -> None:
    arrow = "↑" if res.headline_uplift_pct >= 0 else "↓"
    print()
    print(title)
    print("=" * 60)
    print(f"  HEADLINE UPLIFT: {res.headline_uplift_pct:+.2f}%   {arrow}")
    print(f"  S_global:        {res.s_global:.4f}")
    print()
    print("Guardrails:")
    if res.worst_cell is not None:
        block = "BLOCKER" if res.worst_cell_score < res.regression_threshold else "ok"
        print(
            f"  Worst cell:        S_c = {res.worst_cell_score:.3f}  ({block})"
            f"  -- {res.worst_cell.model}, TP={res.worst_cell.tensor_parallel}"
            f", ISL/OSL={res.worst_cell.isl}/{res.worst_cell.osl}"
        )
    print(
        f"  Regressed slots:   {res.n_slots_regressed} of {res.n_slots_total}"
        f"  (r < {res.regression_threshold})"
    )
    print(
        f"  Cap band:          [{res.cap_lo}, {res.cap_hi}]"
        f"   Cells used: {res.cells_used}"
        f"   Cells skipped: {res.cells_skipped_no_overlap}"
    )
    print()
    print("Per-slot global drilldown G_i:")
    for r, label in enumerate(REGIME_LABELS):
        row_parts: list[str] = []
        for phase in (Phase.PREFILL, Phase.DECODE):
            v = res.slot_uplift_pct.get((phase, r))
            if v is None:
                row_parts.append(f"{_phase_short(phase)}: {'(empty)':>8}")
            else:
                row_parts.append(f"{_phase_short(phase)}: {v:+7.2f}%")
        print(f"  {label:<40}  " + "   ".join(row_parts))


def main() -> int:
    p = argparse.ArgumentParser(
        description=(
            "Weighted-capped TIDE uplift across two InferenceX dumps "
            "(production-weighted, regression-aware, gaming-resistant)."
        )
    )
    p.add_argument("baseline_dump", type=Path)
    p.add_argument("candidate_dump", type=Path)
    p.add_argument("--hardware", required=True)
    p.add_argument("--broken-floor", type=float, default=5.0)
    p.add_argument("--cap-lo", type=float, default=DEFAULT_CAP_LO)
    p.add_argument("--cap-hi", type=float, default=DEFAULT_CAP_HI)
    p.add_argument(
        "--regression-threshold",
        type=float,
        default=DEFAULT_REGRESSION_THRESHOLD,
    )
    p.add_argument(
        "--phase",
        choices=["both", "joint", "decode", "prefill"],
        default="joint",
        help=(
            "joint = single 8-slot envelope number (default).  "
            "both = also report decode-only and prefill-only.  "
            "decode/prefill = only that phase."
        ),
    )
    p.add_argument("--include-multinode", action="store_true")
    p.add_argument("--include-disagg", action="store_true")
    args = p.parse_args()

    kw = dict(
        include_multinode=args.include_multinode,
        include_disagg=args.include_disagg,
    )
    base_raw = load_inferencex_dump(args.baseline_dump, args.hardware, **kw)
    cand_raw = load_inferencex_dump(args.candidate_dump, args.hardware, **kw)

    base_cells = set(base_raw)
    cand_cells = set(cand_raw)
    common = base_cells & cand_cells
    added = cand_cells - base_cells
    removed = base_cells - cand_cells

    base_concs = {(c, p.concurrency) for c, pts in base_raw.items() for p in pts}
    cand_concs = {(c, p.concurrency) for c, pts in cand_raw.items() for p in pts}
    common_concs = base_concs & cand_concs

    print()
    print(f"TIDE Uplift: {args.hardware}")
    print("-" * 60)
    print(f"Baseline:  {args.baseline_dump}")
    print(f"Candidate: {args.candidate_dump}")
    print()
    print("Coverage:")
    print(
        f"  Cells: baseline={len(base_cells)}, candidate={len(cand_cells)}, "
        f"common={len(common)}, added={len(added)}, removed={len(removed)}"
    )
    print(
        f"  (cell, conc) points: baseline={len(base_concs)}, "
        f"candidate={len(cand_concs)}, intersected={len(common_concs)}"
    )

    common_kw = dict(
        broken_floor=args.broken_floor,
        cap_lo=args.cap_lo,
        cap_hi=args.cap_hi,
        regression_threshold=args.regression_threshold,
    )

    if args.phase in ("joint", "both"):
        res = compute_uplift(base_raw, cand_raw, **common_kw)
        _print_result("Joint envelope (prefill + decode, 8 slots / cell)", res)

    if args.phase in ("decode", "both"):
        res = compute_uplift_phase(
            base_raw, cand_raw, phase=Phase.DECODE, **common_kw
        )
        _print_result("Decode-only (4 slots / cell)", res)

    if args.phase in ("prefill", "both"):
        res = compute_uplift_phase(
            base_raw, cand_raw, phase=Phase.PREFILL, **common_kw
        )
        _print_result("Prefill-only (4 slots / cell)", res)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
