"""Cross-snapshot uplift scoring for TIDE measurements.

Where `score.py` answers "how fast is this system in absolute terms?", this
module answers "did the next release improve over a baseline, honestly, with
no easy way to game low-interactivity wins?".

Per (cell, regime, phase) slot we form the ratio

    r_{i,c} = candidate_geomean_{i,c} / baseline_geomean_{i,c}

clip it into a configurable band (default [0.5, 2.0]) and take a weighted
geometric mean over all surviving slots. Default slot weights are
proportional to the concurrency span each regime covers
(R1=1.56%, R2=4.69%, R3=18.75%, R4=75.0%), split 50/50 between PREFILL and
DECODE. Pass production token-share or GPU-hour-share via `slot_weights`
when you have it.

Three design choices keep the headline honest:

  (a) GEOMEAN OF RATIOS, no clip at zero. A 0.91x slot offsets a 1.10x
      slot (1.10 * 0.91 = 1.001), so regressions are visible.
  (b) WEIGHTS w_i proportional to concurrency span (R4 = 75%). A 4x R1
      gaming spike — capped at 2x and weighted at 0.78% — contributes at
      most exp(0.0078 * ln 2) - 1 = +0.54% to the cell, while a 0.9x
      regression on a 37.5%-weighted decode slot costs
      1 - exp(0.375 * ln 0.9) = -3.94%. Asymmetry is intentional.
  (c) RATIO CAP [cap_lo, cap_hi]. Stops a single slot (broken-cell fix
      or 4x gaming spike) from dictating the headline.

Three guardrails are returned alongside the headline:

  - worst-cell score      min_c S_c                (one broken cell)
  - count of regressed    | { (i,c) : r_{i,c} < threshold } |
                                                   (cherry-picking)
  - per-slot drilldown    G_i = exp(sum_c u_c ln r_{i,c})
                                                   (gains in one regime)

`compute_uplift()` scores both phases jointly (8 slots / cell) so the
headline reflects the entire prefill+decode envelope of a release.
`compute_uplift_phase()` mirrors `compute_tide(phase=...)` when you
need a per-phase number.

See DESIGN_UPLIFT.md for the full rationale and worked numerical
examples (clip [0.5, 2.0]).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from statistics import geometric_mean
from typing import Optional

from .score import (
    Cell,
    OperatingPoint,
    Phase,
    REGIMES,
    intersect_measurements,
    regime_of,
)


# ---------------------------------------------------------------------------
# Default weights and caps
# ---------------------------------------------------------------------------

# Concurrency spans of the four regimes: R1=4, R2=12, R3=48, R4=192.
CONCURRENCY_SPANS: tuple[int, ...] = tuple(hi - lo + 1 for lo, hi in REGIMES)
_TOTAL_SPAN: int = sum(CONCURRENCY_SPANS)

# Production-realistic regime shape: R1=1.56%, R2=4.69%, R3=18.75%, R4=75%.
DEFAULT_REGIME_WEIGHT: tuple[float, ...] = tuple(
    s / _TOTAL_SPAN for s in CONCURRENCY_SPANS
)

# Default split between phases (PREFILL, DECODE) within each regime.
DEFAULT_PHASE_SPLIT: dict[Phase, float] = {
    Phase.PREFILL: 0.5,
    Phase.DECODE: 0.5,
}

# Default ratio cap. Lower bound < 1 keeps regressions visible; upper bound > 1
# stops a single 4x slot (gaming spike or broken-cell fix) from dictating
# the headline.
DEFAULT_CAP_LO: float = 0.5
DEFAULT_CAP_HI: float = 2.0

# Threshold for the cherry-pick guardrail: slots with r < this are flagged
# as "regressed" and counted, and the worst-cell score uses the same line
# as a release blocker.
DEFAULT_REGRESSION_THRESHOLD: float = 0.95


def default_slot_weights() -> dict[tuple[Phase, int], float]:
    """Return the default 8-slot weight vector keyed by (phase, regime_idx).

    Sums to 1.0. Production-realistic in shape:

        R1 (1-4)    -> 1.56%   R3 (17-64)  -> 18.75%
        R2 (5-16)   -> 4.69%   R4 (65-256) -> 75.00%

    Then split 50/50 between PREFILL and DECODE.
    """
    return {
        (phase, r): DEFAULT_PHASE_SPLIT[phase] * DEFAULT_REGIME_WEIGHT[r]
        for phase in (Phase.PREFILL, Phase.DECODE)
        for r in range(len(REGIMES))
    }


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class UpliftResult:
    """A scored release-over-baseline run.

    headline_uplift_pct is the single number to report; the rest are the
    guardrails and drilldown described in the module docstring.
    """

    headline_uplift_pct: float
    s_global: float

    cell_scores: dict[Cell, float]
    cell_uplift_pct: dict[Cell, float]

    worst_cell: Optional[Cell]
    worst_cell_score: float

    slot_uplift_pct: dict[tuple[Phase, int], float]

    n_slots_total: int
    n_slots_regressed: int

    cells_used: int = 0
    cells_skipped_no_overlap: int = 0

    cap_lo: float = DEFAULT_CAP_LO
    cap_hi: float = DEFAULT_CAP_HI
    regression_threshold: float = DEFAULT_REGRESSION_THRESHOLD

    cell_weights: dict[Cell, float] = field(default_factory=dict)
    slot_weights: dict[tuple[Phase, int], float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Internal: per-cell, per-(phase, regime) geomean over raw products
# ---------------------------------------------------------------------------

def _cell_slot_geomeans(
    points: list[OperatingPoint],
    *,
    broken_floor: float,
) -> dict[tuple[Phase, int], float]:
    """Return {(phase, regime_idx): geomean(product)} for one cell.

    Mirrors the inner loop of `compute_tide()` but produces both phases at
    once, since we need 8 slots (4 regimes x 2 phases) per cell.
    """
    by_slot: dict[tuple[Phase, int], list[float]] = defaultdict(list)
    for p in points:
        r = regime_of(p.concurrency)
        if r is None:
            continue
        for phase in (Phase.PREFILL, Phase.DECODE):
            prod = p.product(phase)
            if prod < broken_floor:
                continue
            by_slot[(phase, r)].append(prod)
    return {slot: geometric_mean(vs) for slot, vs in by_slot.items()}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_uplift(
    baseline: dict[Cell, list[OperatingPoint]],
    candidate: dict[Cell, list[OperatingPoint]],
    *,
    broken_floor: float = 5.0,
    cap_lo: float = DEFAULT_CAP_LO,
    cap_hi: float = DEFAULT_CAP_HI,
    regression_threshold: float = DEFAULT_REGRESSION_THRESHOLD,
    slot_weights: Optional[dict[tuple[Phase, int], float]] = None,
    cell_weights: Optional[dict[Cell, float]] = None,
) -> UpliftResult:
    """Score `candidate` against `baseline` with the weighted-capped geomean.

    Per (cell, phase, regime) slot we compute

        r = candidate_geomean / baseline_geomean

    clip into [cap_lo, cap_hi], and take a weighted geomean per cell using
    `slot_weights`. The per-cell scores are aggregated by the same operation
    across cells using `cell_weights`.

    Both measurement sets are first restricted to their shared (cell,
    concurrency) coverage via `intersect_measurements`, so the result
    reflects per-config performance change rather than sweep-matrix changes.

    Args:
      baseline:  cell -> operating points for the baseline release
      candidate: cell -> operating points for the new release
      broken_floor: per-phase product threshold to drop broken sweeps
        (matches `compute_tide`).
      cap_lo, cap_hi: ratio clip band. See module docstring.
      regression_threshold: a slot or cell with ratio below this is flagged.
      slot_weights: {(phase, regime_idx): weight}. Default = production-
        realistic split, see `default_slot_weights()`. Per-cell weights are
        renormalised over the slots that actually appear in that cell, so
        cells with partial coverage still contribute correctly.
      cell_weights: {cell: weight}. Default = uniform across cells that
        survive intersection. Renormalised to sum to 1.

    Returns:
      UpliftResult with headline_uplift_pct and the three guardrails.

    Raises:
      ValueError: if the inputs are empty, the caps are invalid, or no
        (cell, slot) pair survives intersection + floor.
    """
    if not baseline or not candidate:
        raise ValueError("compute_uplift requires non-empty measurement sets")
    if cap_lo <= 0 or cap_hi <= 0 or cap_lo > cap_hi:
        raise ValueError(
            f"invalid cap band: cap_lo={cap_lo}, cap_hi={cap_hi}"
        )

    if slot_weights is None:
        slot_weights = default_slot_weights()

    base, cand = intersect_measurements(baseline, candidate)
    if not base:
        raise ValueError(
            "baseline and candidate share no (cell, concurrency) coverage"
        )

    base_slot: dict[Cell, dict[tuple[Phase, int], float]] = {}
    cand_slot: dict[Cell, dict[tuple[Phase, int], float]] = {}
    for cell in base:
        b = _cell_slot_geomeans(base[cell], broken_floor=broken_floor)
        c = _cell_slot_geomeans(cand[cell], broken_floor=broken_floor)
        shared = b.keys() & c.keys()
        if not shared:
            continue
        base_slot[cell] = {s: b[s] for s in shared}
        cand_slot[cell] = {s: c[s] for s in shared}

    cells_skipped = len(base) - len(base_slot)
    if not base_slot:
        raise ValueError(
            "no (cell, slot) pair survived broken_floor on both sides"
        )

    # Per-cell weighted-capped geomean of ratios.
    cell_scores: dict[Cell, float] = {}
    raw_ratios_per_slot: dict[tuple[Phase, int], list[tuple[Cell, float]]] = (
        defaultdict(list)
    )
    n_slots_total = 0
    n_slots_regressed = 0

    for cell in base_slot:
        # Only slots with positive declared weight participate. This lets
        # callers restrict scoring to a subset of slots (e.g. a single phase
        # via compute_uplift_phase) by passing slot_weights with the others
        # set to zero.
        local_w = {
            s: slot_weights.get(s, 0.0)
            for s in base_slot[cell]
            if slot_weights.get(s, 0.0) > 0
        }
        wsum = sum(local_w.values())
        if wsum <= 0:
            continue
        local_w = {s: w / wsum for s, w in local_w.items()}

        log_s = 0.0
        for s, w in local_w.items():
            r = cand_slot[cell][s] / base_slot[cell][s]
            n_slots_total += 1
            if r < regression_threshold:
                n_slots_regressed += 1
            r_capped = min(max(r, cap_lo), cap_hi)
            log_s += w * math.log(r_capped)
            raw_ratios_per_slot[s].append((cell, r))

        cell_scores[cell] = math.exp(log_s)

    if not cell_scores:
        raise ValueError(
            "no cell produced a finite weighted geomean "
            "(check slot_weights coverage)"
        )

    # Aggregate across cells with cell_weights (default uniform).
    if cell_weights is None:
        cell_weights = {cell: 1.0 for cell in cell_scores}
    used_cw = {c: cell_weights.get(c, 0.0) for c in cell_scores}
    cwsum = sum(used_cw.values())
    if cwsum <= 0:
        raise ValueError(
            "supplied cell_weights sum to zero across surviving cells"
        )
    used_cw = {c: w / cwsum for c, w in used_cw.items()}

    log_global = sum(used_cw[c] * math.log(s) for c, s in cell_scores.items())
    s_global = math.exp(log_global)

    cell_uplift_pct = {c: (s - 1.0) * 100.0 for c, s in cell_scores.items()}
    worst_cell, worst_score = min(cell_scores.items(), key=lambda kv: kv[1])

    # Per-slot global drilldown G_i (cell-weighted geomean of unclipped ratios).
    slot_uplift_pct: dict[tuple[Phase, int], float] = {}
    for s, items in raw_ratios_per_slot.items():
        local_cw = {c: used_cw.get(c, 0.0) for c, _ in items}
        denom = sum(local_cw.values())
        if denom <= 0:
            continue
        log_g = sum(
            (local_cw[c] / denom) * math.log(r)
            for c, r in items
            if r > 0
        )
        slot_uplift_pct[s] = (math.exp(log_g) - 1.0) * 100.0

    return UpliftResult(
        headline_uplift_pct=(s_global - 1.0) * 100.0,
        s_global=s_global,
        cell_scores=cell_scores,
        cell_uplift_pct=cell_uplift_pct,
        worst_cell=worst_cell,
        worst_cell_score=worst_score,
        slot_uplift_pct=slot_uplift_pct,
        n_slots_total=n_slots_total,
        n_slots_regressed=n_slots_regressed,
        cells_used=len(cell_scores),
        cells_skipped_no_overlap=cells_skipped,
        cap_lo=cap_lo,
        cap_hi=cap_hi,
        regression_threshold=regression_threshold,
        cell_weights=used_cw,
        slot_weights=slot_weights,
    )


def compute_uplift_phase(
    baseline: dict[Cell, list[OperatingPoint]],
    candidate: dict[Cell, list[OperatingPoint]],
    *,
    phase: Phase = Phase.DECODE,
    broken_floor: float = 5.0,
    cap_lo: float = DEFAULT_CAP_LO,
    cap_hi: float = DEFAULT_CAP_HI,
    regression_threshold: float = DEFAULT_REGRESSION_THRESHOLD,
    regime_weights: Optional[tuple[float, ...]] = None,
    cell_weights: Optional[dict[Cell, float]] = None,
) -> UpliftResult:
    """Same as `compute_uplift` but restricted to one phase (4 slots / cell).

    Mirrors `compute_tide(phase=...)`. Use this for phase-by-phase reporting
    when you do not want to pre-commit to a prefill/decode weighting; use the
    joint `compute_uplift()` when you want a single envelope number.
    """
    if regime_weights is None:
        regime_weights = DEFAULT_REGIME_WEIGHT
    s = sum(regime_weights)
    if s <= 0:
        raise ValueError("regime_weights must sum to a positive value")
    regime_weights = tuple(w / s for w in regime_weights)
    slot_weights = {(phase, r): w for r, w in enumerate(regime_weights)}

    return compute_uplift(
        baseline,
        candidate,
        broken_floor=broken_floor,
        cap_lo=cap_lo,
        cap_hi=cap_hi,
        regression_threshold=regression_threshold,
        slot_weights=slot_weights,
        cell_weights=cell_weights,
    )
