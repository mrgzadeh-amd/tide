"""TIDE — Throughput × Interactivity Density Envelope."""

from .score import (
    Cell,
    OperatingPoint,
    REGIMES,
    REGIME_LABELS,
    TideResult,
    compute_tide,
    intersect_measurements,
    regime_of,
)

__all__ = [
    "Cell",
    "OperatingPoint",
    "REGIMES",
    "REGIME_LABELS",
    "TideResult",
    "compute_tide",
    "intersect_measurements",
    "regime_of",
]
