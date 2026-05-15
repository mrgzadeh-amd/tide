"""Core TIDE scoring algorithm.

Data-source-agnostic. The InferenceX loader (and any other loader) produces
`dict[Cell, list[OperatingPoint]]`, which `compute_tide()` consumes.

Two phases are tracked separately:
  Phase.DECODE  — score = output_tput_per_gpu × decode_interactivity (= 1/TPOT)
  Phase.PREFILL — score = input_tput_per_gpu × prefill_interactivity (= ISL/TTFT)

Both products have units of tokens²/(sec²·GPU·user). They are reported as
separate TIDE numbers — combining them into a single scalar would require
a workload-specific weighting we don't impose by default.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from statistics import geometric_mean
from typing import Callable, Optional


class Phase(str, Enum):
    """Inference phase being scored.

    DECODE: steady-state output token generation. The product is
      output_tput_per_gpu × (1/TPOT). This is what dominates user-perceived
      latency for long generations.

    PREFILL: first-token / context-processing phase. The product is
      input_tput_per_gpu × (ISL/TTFT). This dominates user-perceived latency
      for short prompts or RAG-style workloads with large context.
    """

    DECODE = "decode"
    PREFILL = "prefill"


@dataclass(frozen=True)
class Cell:
    """The identity tuple defining one config to sweep concurrency over."""

    model: str
    framework: str
    precision: str
    tensor_parallel: int
    isl: int
    osl: int


@dataclass(frozen=True)
class OperatingPoint:
    """A single (concurrency, decode-metrics, prefill-metrics) measurement.

    All four metric fields are required — both phases must be present so that
    `compute_tide(..., phase=PREFILL)` produces meaningful output. The
    InferenceX loader fills both from the row's metrics blob.

    Interactivity is the user-perceived rate in tokens/sec/user:
      decode_interactivity  = 1 / TPOT
      prefill_interactivity = ISL / TTFT  (prefill rate experienced by the user)
    """

    concurrency: int
    decode_throughput_per_gpu: float       # output tokens/sec/GPU
    decode_interactivity: float            # = 1/TPOT
    prefill_throughput_per_gpu: float      # input tokens/sec/GPU
    prefill_interactivity: float           # = ISL/TTFT

    def product(self, phase: Phase) -> float:
        if phase is Phase.DECODE:
            return self.decode_throughput_per_gpu * self.decode_interactivity
        return self.prefill_throughput_per_gpu * self.prefill_interactivity


# Disjoint log-uniform bins matching the power-of-2 sweep (step_size=2 in
# the InferenceX `generate_sweep_configs.py`).
REGIMES: list[tuple[int, int]] = [
    (1, 4),
    (5, 16),
    (17, 64),
    (65, 256),
]

REGIME_LABELS: list[str] = [
    "R1 [conc 1-4]    Interactive",
    "R2 [conc 5-16]   Light multi-user",
    "R3 [conc 17-64]  Moderate batch",
    "R4 [conc 65-256] Heavy batch",
]


def regime_of(concurrency: int) -> int | None:
    """Return regime index (0-3) for a concurrency, or None if out of range."""
    for i, (lo, hi) in enumerate(REGIMES):
        if lo <= concurrency <= hi:
            return i
    return None


@dataclass
class TideResult:
    """A scored TIDE run. headline is the single number; the rest are diagnostics.

    When normalized=True, headline is in (0, 1] — a fraction of the supplied
    roofline ceiling. When normalized=False (default), headline is in the
    raw product units `tokens²/(sec²·GPU·user)`.
    """

    phase: Phase
    headline: float
    regime_scores: dict[int, float]
    per_model_scores: dict[str, float]
    per_model_regime_scores: dict[str, dict[int, float]] = field(default_factory=dict)
    cells_used: int = 0
    cells_excluded: int = 0
    cells_missing_roofline: int = 0
    broken_floor: float = 0.0
    normalized: bool = False


def compute_tide(
    measurements: dict[Cell, list[OperatingPoint]],
    *,
    phase: Phase = Phase.DECODE,
    broken_floor: float = 5.0,
    roofline: Optional[Callable[[Cell, int, Phase], Optional[float]]] = None,
) -> TideResult:
    """Score a set of measurements for one phase.

    Args:
      measurements: cell -> list of operating points. The caller is
        responsible for deduplicating multi-measurement (cell, conc) pairs
        before calling this (the loader does "keep latest by date").
      phase: which phase to score. Defaults to DECODE.
      broken_floor: exclude operating points where (product for this phase)
        is below this value. Tuned to separate working configs from broken
        / WIP runs.
      roofline: optional callable (cell, conc, phase) -> roofline_product
        or None. When provided, each measured product is divided by its
        roofline before binning, producing utilization fractions. Cells
        where the roofline is unavailable for any kept point are excluded
        and counted under cells_missing_roofline.

    Raises:
      ValueError: if no measurements survive filtering.
    """
    if not measurements:
        raise ValueError("compute_tide called with empty measurements")

    cell_scores_by_model: dict[str, list[float]] = defaultdict(list)
    regime_scores_by_model: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cells_used = 0
    cells_excluded = 0
    cells_missing_roofline = 0

    for cell, points in measurements.items():
        # First pass: filter by broken_floor and assign regimes.
        kept: list[tuple[int, float]] = []   # (regime_idx, product)
        for p in points:
            prod = p.product(phase)
            if prod < broken_floor:
                continue
            r = regime_of(p.concurrency)
            if r is None:
                continue
            kept.append((r, prod))
            # Note: prod may be replaced below if roofline supplied.

        if not kept:
            cells_excluded += 1
            continue

        # Second pass: normalize by roofline if requested. Cell drops out
        # entirely if any kept point lacks a roofline.
        if roofline is not None:
            normalized: list[tuple[int, float]] = []
            missing = False
            for p in points:
                prod = p.product(phase)
                if prod < broken_floor:
                    continue
                r = regime_of(p.concurrency)
                if r is None:
                    continue
                ceiling = roofline(cell, p.concurrency, phase)
                if ceiling is None or ceiling <= 0:
                    missing = True
                    break
                normalized.append((r, prod / ceiling))
            if missing:
                cells_missing_roofline += 1
                continue
            kept = normalized

        by_regime: dict[int, list[float]] = defaultdict(list)
        for r, v in kept:
            by_regime[r].append(v)

        cells_used += 1
        regime_geomeans = {r: geometric_mean(vs) for r, vs in by_regime.items()}
        cell_score = geometric_mean(regime_geomeans.values())
        cell_scores_by_model[cell.model].append(cell_score)
        for r, v in regime_geomeans.items():
            regime_scores_by_model[cell.model][r].append(v)

    if not cell_scores_by_model:
        raise ValueError(
            f"No cells survived broken_floor={broken_floor} for phase={phase.value}. "
            f"All {cells_excluded} cells had every operating point below the floor"
            + (f", and {cells_missing_roofline} cells lacked a roofline."
               if cells_missing_roofline else ".")
        )

    per_model_scores = {m: geometric_mean(scs) for m, scs in cell_scores_by_model.items()}
    headline = geometric_mean(per_model_scores.values())

    per_model_regime_scores: dict[str, dict[int, float]] = {}
    for m, regimes in regime_scores_by_model.items():
        per_model_regime_scores[m] = {r: geometric_mean(vs) for r, vs in regimes.items()}

    regime_scores: dict[int, float] = {}
    for r in range(len(REGIMES)):
        model_scores_for_r = [
            per_model_regime_scores[m][r]
            for m in per_model_regime_scores
            if r in per_model_regime_scores[m]
        ]
        if model_scores_for_r:
            regime_scores[r] = geometric_mean(model_scores_for_r)

    return TideResult(
        phase=phase,
        headline=headline,
        regime_scores=regime_scores,
        per_model_scores=per_model_scores,
        per_model_regime_scores=per_model_regime_scores,
        cells_used=cells_used,
        cells_excluded=cells_excluded,
        cells_missing_roofline=cells_missing_roofline,
        broken_floor=broken_floor,
        normalized=roofline is not None,
    )


def compute_tide_both(
    measurements: dict[Cell, list[OperatingPoint]],
    *,
    broken_floor: float = 5.0,
    roofline: Optional[Callable[[Cell, int, Phase], Optional[float]]] = None,
) -> tuple[TideResult, TideResult]:
    """Convenience: score both phases at once.

    Returns:
      (decode_result, prefill_result)
    """
    return (
        compute_tide(measurements, phase=Phase.DECODE,
                     broken_floor=broken_floor, roofline=roofline),
        compute_tide(measurements, phase=Phase.PREFILL,
                     broken_floor=broken_floor, roofline=roofline),
    )


def intersect_measurements(
    a: dict[Cell, list[OperatingPoint]],
    b: dict[Cell, list[OperatingPoint]],
) -> tuple[dict[Cell, list[OperatingPoint]], dict[Cell, list[OperatingPoint]]]:
    """Restrict two measurement sets to their shared (cell, concurrency) coverage.

    Used for cross-snapshot improvement tracking. Cells present in only one
    snapshot, or concurrencies swept only in one, are dropped. The returned
    pair has identical (cell, concurrency) keys; only the measured values
    differ.

    Returns:
      (a_intersected, b_intersected)
    """
    shared_cells = set(a) & set(b)
    a_out: dict[Cell, list[OperatingPoint]] = {}
    b_out: dict[Cell, list[OperatingPoint]] = {}
    for cell in shared_cells:
        a_concs = {p.concurrency: p for p in a[cell]}
        b_concs = {p.concurrency: p for p in b[cell]}
        shared_concs = a_concs.keys() & b_concs.keys()
        if not shared_concs:
            continue
        a_out[cell] = [a_concs[c] for c in sorted(shared_concs)]
        b_out[cell] = [b_concs[c] for c in sorted(shared_concs)]
    return a_out, b_out
