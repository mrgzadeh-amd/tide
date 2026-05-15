"""Roofline-normalized TIDE scoring.

A roofline is a per-operating-point ceiling on the achievable
`Throughput × Interactivity` product. Dividing the measured product by the
roofline turns TIDE into a utilization fraction in (0, 1], comparable across
hardware platforms.

Two roofline sources are provided:

  AnalyticalRoofline   — closed-form from hardware specs + model facts.
                         Decode is HBM-bandwidth-bound; prefill is FLOP-bound.

  EmpiricalBestRoofline — per-cell best-observed product across the swept
                         concurrencies. Free, but inflates utilization toward
                         1.0 by construction.

Both implement the `Roofline` protocol — any callable
`(cell, concurrency, phase) -> float | None` works. Returning None means
"no roofline available for this point"; the scorer drops the whole cell from
the normalized score and tallies it under `cells_missing_roofline`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

from .score import Cell, OperatingPoint, Phase


class Roofline(Protocol):
    """A callable that returns the roofline product for a given operating point.

    Args:
      cell: the configuration identity.
      concurrency: number of concurrent requests at this operating point.
      phase: Phase.DECODE or Phase.PREFILL.

    Returns:
      The roofline product (throughput_per_gpu × interactivity ceiling), or
      None if no roofline is available for this point.
    """

    def __call__(self, cell: Cell, concurrency: int, phase: Phase) -> float | None: ...


@dataclass(frozen=True)
class HardwareSpec:
    """Per-GPU specs needed for analytical rooflines.

    Use the FLOPS rating that matches the model's quantization. For example
    use the FP8 rating when scoring an FP8 inference run.
    """

    name: str
    hbm_bandwidth_bytes_per_sec: float  # per GPU
    peak_flops_per_sec: float           # per GPU, at the model's quantization


@dataclass(frozen=True)
class ModelSpec:
    """Per-model facts needed for analytical rooflines."""

    name: str
    weight_bytes_total: float       # all weights summed (e.g. 70B params * 1 B/param at FP8)
    flops_per_input_token: float    # forward-pass FLOPs per token (typically ~2 * params for dense)
    kv_bytes_per_token: float       # KV cache bytes per token per user, summed over layers


class AnalyticalRoofline:
    """Closed-form roofline from hardware + model specs.

    Decode formula (HBM-bound):
      time_per_step      = (W + conc * KV * avg_pos) / (TP * HBM_per_gpu)
      interactivity_max  = 1 / time_per_step
      tput_per_gpu_max   = conc / (TP * time_per_step)
      decode_product_max = tput_per_gpu_max * interactivity_max

    Prefill formula (FLOP-bound dense, batched across concurrent requests):
      total_FLOPS_avail  = TP * peak_FLOPS_per_gpu
      tput_per_gpu_max   = peak_FLOPS_per_gpu / FLOPs_per_token  (full-saturation)
      intvty_max(C)      = total_FLOPS_avail / (C * FLOPs_per_token)
                         (each of C requests gets fair share of compute)
      product_max(C)     = tput_per_gpu_max * intvty_max(C)

    Limitations:
      - Decode model assumes attention is dominated by KV read traffic, which
        is true for typical ISL/OSL ratios but underestimates attention cost
        at very long contexts.
      - Prefill model ignores attention's O(ISL²) cost. Valid for short-ish
        ISL or where the linear cost dominates.
      - Prefill intvty bound assumes fair-share scheduling of prefill across
        concurrent requests. The true roofline (single isolated request) is
        higher by a factor of C; we use the fair-share form because it
        matches what is realistically achievable with continuous batching.
      - Both ignore communication overhead from tensor parallelism.

    The numbers are upper bounds on what's achievable in steady state, so
    achieved/roofline ratios are honest in the conservative direction.
    """

    def __init__(self, hardware: HardwareSpec, models: dict[str, ModelSpec]) -> None:
        self.hardware = hardware
        self.models = models

    def __call__(self, cell: Cell, concurrency: int, phase: Phase) -> float | None:
        model = self.models.get(cell.model)
        if model is None:
            return None
        if phase is Phase.DECODE:
            return self._decode(cell, concurrency, model)
        return self._prefill(cell, concurrency, model)

    def _decode(self, cell: Cell, conc: int, model: ModelSpec) -> float:
        TP = cell.tensor_parallel
        # Average KV cache position over the OSL window: midpoint of [ISL, ISL+OSL]
        avg_position = cell.isl + cell.osl / 2.0
        bytes_per_step = (
            model.weight_bytes_total
            + conc * avg_position * model.kv_bytes_per_token
        )
        hbm_total = TP * self.hardware.hbm_bandwidth_bytes_per_sec
        time_per_step = bytes_per_step / hbm_total
        intvty_max = 1.0 / time_per_step
        tput_per_gpu_max = conc / (TP * time_per_step)
        return tput_per_gpu_max * intvty_max

    def _prefill(self, cell: Cell, conc: int, model: ModelSpec) -> float:
        TP = cell.tensor_parallel
        peak = self.hardware.peak_flops_per_sec
        F = model.flops_per_input_token
        # Fair-share concurrency model: total compute splits across C requests.
        tput_per_gpu_max = peak / F
        intvty_max = (TP * peak) / (conc * F)
        return tput_per_gpu_max * intvty_max


class EmpiricalBestRoofline:
    """Per-cell best-observed product as the "roofline."

    Constructed from a measurement set, returns the max product seen across
    concurrency points for each (cell, phase). Useful when no theoretical
    roofline is available — but note that by construction the best-observed
    point sits at exactly 1.0, so a score of 0.6 means "60% of the best
    measured point," NOT "60% of the silicon's theoretical max."

    For trend tracking across snapshots, the roofline must be computed once
    from a reference snapshot and held constant, otherwise the ratio is
    against a moving target.
    """

    def __init__(self, measurements: dict[Cell, list[OperatingPoint]]) -> None:
        self._best: dict[tuple[Cell, Phase], float] = {}
        for cell, points in measurements.items():
            for phase in (Phase.DECODE, Phase.PREFILL):
                products = [p.product(phase) for p in points]
                positive = [v for v in products if v > 0]
                if positive:
                    self._best[(cell, phase)] = max(positive)

    def __call__(self, cell: Cell, concurrency: int, phase: Phase) -> float | None:
        # Best-observed roofline is concurrency-independent — same ceiling for
        # all conc points within a cell.
        return self._best.get((cell, phase))
