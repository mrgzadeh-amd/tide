"""Core TIDE scoring algorithm.

Data-source-agnostic. The InferenceX loader and any other loader produce
`dict[Cell, list[OperatingPoint]]`, which `compute_tide()` consumes.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from statistics import geometric_mean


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
    """A single (concurrency, throughput, interactivity) measurement."""

    concurrency: int
    throughput_per_gpu: float
    interactivity: float

    @property
    def product(self) -> float:
        return self.throughput_per_gpu * self.interactivity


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
    """A scored TIDE run. headline is the single number; the rest are diagnostics."""

    headline: float
    regime_scores: dict[int, float]
    per_model_scores: dict[str, float]
    per_model_regime_scores: dict[str, dict[int, float]] = field(default_factory=dict)
    cells_used: int = 0
    cells_excluded: int = 0
    broken_floor: float = 0.0


def compute_tide(
    measurements: dict[Cell, list[OperatingPoint]],
    *,
    broken_floor: float = 5.0,
) -> TideResult:
    """Score a set of measurements.

    Args:
      measurements: cell -> list of operating points. The same cell appearing
        multiple times must already be deduplicated by the caller (the loader
        is responsible for "keep latest" semantics).
      broken_floor: exclude operating points where T/G × intvty < this value.
        Empirically separates working configs (50-10000+) from broken/WIP
        runs (< 5).

    Raises:
      ValueError: if no measurements survive filtering. This is fail-fast — a
        run that produces nothing is broken, not a 0.0 score.
    """
    if not measurements:
        raise ValueError("compute_tide called with empty measurements")

    cell_scores_by_model: dict[str, list[float]] = defaultdict(list)
    regime_scores_by_model: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cells_used = 0
    cells_excluded = 0

    for cell, points in measurements.items():
        by_regime: dict[int, list[float]] = defaultdict(list)
        for p in points:
            prod = p.product
            if prod < broken_floor:
                continue
            r = regime_of(p.concurrency)
            if r is None:
                continue
            by_regime[r].append(prod)

        if not by_regime:
            cells_excluded += 1
            continue

        cells_used += 1
        regime_geomeans = {r: geometric_mean(vs) for r, vs in by_regime.items()}
        cell_score = geometric_mean(regime_geomeans.values())
        cell_scores_by_model[cell.model].append(cell_score)
        for r, v in regime_geomeans.items():
            regime_scores_by_model[cell.model][r].append(v)

    if not cell_scores_by_model:
        raise ValueError(
            f"No cells survived broken_floor={broken_floor}. "
            f"All {cells_excluded} cells had every operating point below the floor."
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
        headline=headline,
        regime_scores=regime_scores,
        per_model_scores=per_model_scores,
        per_model_regime_scores=per_model_regime_scores,
        cells_used=cells_used,
        cells_excluded=cells_excluded,
        broken_floor=broken_floor,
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
