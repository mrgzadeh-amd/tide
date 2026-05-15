"""TIDE — Throughput × Interactivity Density Envelope."""

from .roofline import (
    AnalyticalRoofline,
    EmpiricalBestRoofline,
    HardwareSpec,
    ModelSpec,
    Roofline,
)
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
    "AnalyticalRoofline",
    "Cell",
    "EmpiricalBestRoofline",
    "HardwareSpec",
    "ModelSpec",
    "OperatingPoint",
    "Phase",
    "REGIMES",
    "REGIME_LABELS",
    "Roofline",
    "TideResult",
    "compute_tide",
    "compute_tide_both",
    "intersect_measurements",
    "regime_of",
]
