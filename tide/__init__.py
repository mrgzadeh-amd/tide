"""TIDE — Throughput × Interactivity Density Envelope."""

from .score import (
    Cell,
    OperatingPoint,
    Phase,
    REGIMES,
    REGIME_LABELS,
    TideResult,
    compute_tide,
    compute_tide_both,
    intersect_measurements,
    regime_of,
)

__all__ = [
    "Cell",
    "OperatingPoint",
    "Phase",
    "REGIMES",
    "REGIME_LABELS",
    "TideResult",
    "compute_tide",
    "compute_tide_both",
    "intersect_measurements",
    "regime_of",
]
