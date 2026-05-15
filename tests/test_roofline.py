"""Tests for roofline normalization."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tide.roofline import (
    AnalyticalRoofline,
    EmpiricalBestRoofline,
    HardwareSpec,
    ModelSpec,
)
from tide.score import Cell, OperatingPoint, Phase, compute_tide


def _cell(model: str = "llama70b", tp: int = 4, isl: int = 1024, osl: int = 1024) -> Cell:
    return Cell(
        model=model,
        framework="vllm",
        precision="fp8",
        tensor_parallel=tp,
        isl=isl,
        osl=osl,
    )


def _point(conc: int, product: float, prefill_product: float | None = None) -> OperatingPoint:
    if prefill_product is None:
        prefill_product = product
    d = math.sqrt(product)
    p = math.sqrt(prefill_product)
    return OperatingPoint(
        concurrency=conc,
        decode_throughput_per_gpu=d,
        decode_interactivity=d,
        prefill_throughput_per_gpu=p,
        prefill_interactivity=p,
    )


# ---------- EmpiricalBestRoofline ----------


def test_empirical_returns_best_observed_product_per_cell():
    cell = _cell()
    points = [
        _point(conc=4, product=100.0, prefill_product=200.0),
        _point(conc=8, product=400.0, prefill_product=800.0),
        _point(conc=16, product=300.0, prefill_product=600.0),
    ]
    rf = EmpiricalBestRoofline({cell: points})

    # Max decode product across the three concs is 400 (conc=8)
    assert math.isclose(rf(cell, 4, Phase.DECODE), 400.0, rel_tol=1e-9)
    assert math.isclose(rf(cell, 8, Phase.DECODE), 400.0, rel_tol=1e-9)
    # Concurrency-independent (same ceiling for all conc within the cell)
    assert rf(cell, 16, Phase.DECODE) == rf(cell, 4, Phase.DECODE)
    # Prefill max is 800
    assert math.isclose(rf(cell, 4, Phase.PREFILL), 800.0, rel_tol=1e-9)


def test_empirical_returns_none_for_unseen_cell():
    rf = EmpiricalBestRoofline({})
    assert rf(_cell(), 4, Phase.DECODE) is None


def test_empirical_normalization_yields_unit_score_for_full_envelope():
    """If every operating point happens to be the best in its cell, the
    headline should be exactly 1.0. This is a degenerate case (single-point
    cells) but verifies the normalization math.
    """
    measurements = {
        _cell(model="A"): [_point(conc=4, product=100.0)],
        _cell(model="B"): [_point(conc=4, product=400.0)],
    }
    rf = EmpiricalBestRoofline(measurements)

    result = compute_tide(measurements, broken_floor=0, roofline=rf)
    assert result.normalized
    assert math.isclose(result.headline, 1.0, rel_tol=1e-9)
    assert math.isclose(result.per_model_scores["A"], 1.0, rel_tol=1e-9)
    assert math.isclose(result.per_model_scores["B"], 1.0, rel_tol=1e-9)


def test_empirical_normalization_with_below_peak_points():
    """A cell with three points 100, 400, 200 normalizes to 0.25, 1.0, 0.5;
    geomean = (0.25 * 1.0 * 0.5)^(1/3) ≈ 0.5. Wrapping through cell→model→
    headline reproduces that.
    """
    cell = _cell()
    points = [
        _point(conc=4, product=100.0),    # 0.25
        _point(conc=8, product=400.0),    # 1.0
        _point(conc=16, product=200.0),   # 0.5
    ]
    # All three are in different regimes (R1, R2, R2): wait conc=8 and 16 both R2.
    # Use distinct regimes for cleaner test:
    points = [
        _point(conc=4, product=100.0),   # R1: 100/400 = 0.25
        _point(conc=8, product=400.0),   # R2: 400/400 = 1.0
        _point(conc=32, product=200.0),  # R3: 200/400 = 0.5
    ]
    rf = EmpiricalBestRoofline({cell: points})
    result = compute_tide({cell: points}, broken_floor=0, roofline=rf)

    # cell score = geomean(0.25, 1.0, 0.5) = (0.125)^(1/3) ≈ 0.5
    expected = (0.25 * 1.0 * 0.5) ** (1.0 / 3.0)
    assert math.isclose(result.headline, expected, rel_tol=1e-9)


# ---------- AnalyticalRoofline ----------


def _toy_hardware() -> HardwareSpec:
    return HardwareSpec(
        name="toy",
        hbm_bandwidth_bytes_per_sec=1e12,    # 1 TB/s
        peak_flops_per_sec=1e15,             # 1 PFLOPS
    )


def _toy_model() -> ModelSpec:
    return ModelSpec(
        name="toy",
        weight_bytes_total=1e10,           # 10 GB weights
        flops_per_input_token=2e10,        # 20 GFLOPs/token
        kv_bytes_per_token=1e5,            # 100 KB/token
    )


def test_analytical_decode_formula():
    """Verify the closed-form decode roofline matches a hand calculation.

    For TP=2, ISL=1024, OSL=1024, conc=4, hardware=toy, model=toy:
      avg_position = 1024 + 1024/2 = 1536
      bytes_per_step = 1e10 + 4*1536*1e5 = 1e10 + 6.144e8 = 1.0614e10
      hbm_total = 2 * 1e12 = 2e12
      time_per_step = 1.0614e10 / 2e12 = 5.307e-3 s
      intvty = 1/5.307e-3 = 188.4
      tput_per_gpu = 4 / (2 * 5.307e-3) = 376.8
      product = 188.4 * 376.8 = 70_993
    """
    hw = _toy_hardware()
    model = _toy_model()
    cell = _cell(tp=2, isl=1024, osl=1024)
    rf = AnalyticalRoofline(hw, {model.name: model})
    # Note: cell.model="llama70b" by default; use toy
    cell_toy = Cell(model="toy", framework="vllm", precision="fp8",
                    tensor_parallel=2, isl=1024, osl=1024)

    avg_pos = 1024 + 512
    bytes_per_step = 1e10 + 4 * avg_pos * 1e5
    hbm_total = 2 * 1e12
    time_per_step = bytes_per_step / hbm_total
    intvty = 1.0 / time_per_step
    tput = 4 / (2 * time_per_step)
    expected = intvty * tput

    actual = rf(cell_toy, concurrency=4, phase=Phase.DECODE)
    assert math.isclose(actual, expected, rel_tol=1e-9)


def test_analytical_prefill_formula():
    """Prefill roofline: tput_per_gpu_max × (TP × peak / (C × F))."""
    hw = _toy_hardware()
    model = _toy_model()
    cell = Cell(model="toy", framework="vllm", precision="fp8",
                tensor_parallel=2, isl=1024, osl=1024)
    rf = AnalyticalRoofline(hw, {model.name: model})

    # tput = peak / F = 1e15 / 2e10 = 5e4
    # intvty(C=4) = 2 * 1e15 / (4 * 2e10) = 2.5e4
    # product = 5e4 * 2.5e4 = 1.25e9
    actual = rf(cell, concurrency=4, phase=Phase.PREFILL)
    expected = (1e15 / 2e10) * (2 * 1e15 / (4 * 2e10))
    assert math.isclose(actual, expected, rel_tol=1e-9)


def test_analytical_returns_none_for_unknown_model():
    rf = AnalyticalRoofline(_toy_hardware(), {"toy": _toy_model()})
    cell_other = Cell(model="unknown", framework="vllm", precision="fp8",
                      tensor_parallel=2, isl=1024, osl=1024)
    assert rf(cell_other, 4, Phase.DECODE) is None
    assert rf(cell_other, 4, Phase.PREFILL) is None


def test_analytical_decode_product_is_non_monotonic_in_concurrency():
    """The decode roofline product depends on concurrency. In the
    weights-dominated regime (C × KV × pos << W) it grows roughly linearly
    with C. In the KV-dominated regime (C × KV × pos >> W) it shrinks as
    1/C. The transition happens around C ≈ W / (KV × avg_pos).

    Verify both regimes by picking C values either side of the transition.
    """
    hw = _toy_hardware()
    model = _toy_model()
    cell = Cell(model="toy", framework="vllm", precision="fp8",
                tensor_parallel=2, isl=1024, osl=1024)
    rf = AnalyticalRoofline(hw, {model.name: model})

    # transition for this toy ≈ W / (KV * avg_pos) = 1e10 / (1e5 * 1536) ≈ 65
    # C=4: weights-dominated → small product
    # C=64: near transition → larger product
    r_low = rf(cell, 4, Phase.DECODE)
    r_mid = rf(cell, 64, Phase.DECODE)
    # Far past transition: KV dominates, product should shrink
    r_high = rf(cell, 2048, Phase.DECODE)

    assert r_low < r_mid     # growing in weights-dominated regime
    assert r_high < r_mid    # shrinking once KV dominates


# ---------- compute_tide with roofline ----------


def test_normalized_result_flagged():
    cell = _cell()
    pts = [_point(conc=4, product=100.0)]
    rf = EmpiricalBestRoofline({cell: pts})
    result = compute_tide({cell: pts}, broken_floor=0, roofline=rf)
    assert result.normalized
    # And the headline is on the (0, 1] scale
    assert 0.0 < result.headline <= 1.0


def test_unnormalized_result_default():
    cell = _cell()
    pts = [_point(conc=4, product=100.0)]
    result = compute_tide({cell: pts}, broken_floor=0)
    assert not result.normalized


def test_cell_with_missing_roofline_excluded():
    """If the roofline returns None for any kept point in a cell, that cell
    is dropped from the normalized score and counted in cells_missing_roofline.
    """
    cell_known = Cell(model="known", framework="vllm", precision="fp8",
                      tensor_parallel=2, isl=1024, osl=1024)
    cell_unknown = Cell(model="unknown", framework="vllm", precision="fp8",
                        tensor_parallel=2, isl=1024, osl=1024)
    pts = {cell_known: [_point(conc=4, product=100.0)],
           cell_unknown: [_point(conc=4, product=100.0)]}
    # Roofline only knows about cell_known
    rf_known_only = lambda cell, conc, phase: 200.0 if cell.model == "known" else None

    result = compute_tide(pts, broken_floor=0, roofline=rf_known_only)
    assert result.cells_used == 1
    assert result.cells_missing_roofline == 1
    # Only the "known" model contributes
    assert set(result.per_model_scores) == {"known"}
    assert math.isclose(result.per_model_scores["known"], 0.5, rel_tol=1e-9)


def test_normalization_ratio_property():
    """For a fixed-roofline lookup, the ratio TIDE_pct_new / TIDE_pct_old
    equals the raw TIDE ratio. The roofline factors out.
    """
    cell = _cell()
    pts_old = [_point(conc=4, product=100.0)]
    pts_new = [_point(conc=4, product=400.0)]

    # Fixed roofline
    rf = lambda cell, conc, phase: 1000.0

    raw_old = compute_tide({cell: pts_old}, broken_floor=0)
    raw_new = compute_tide({cell: pts_new}, broken_floor=0)
    norm_old = compute_tide({cell: pts_old}, broken_floor=0, roofline=rf)
    norm_new = compute_tide({cell: pts_new}, broken_floor=0, roofline=rf)

    raw_ratio = raw_new.headline / raw_old.headline
    norm_ratio = norm_new.headline / norm_old.headline
    assert math.isclose(raw_ratio, norm_ratio, rel_tol=1e-9)


def test_all_cells_missing_roofline_raises():
    """If no cell survives the roofline filter, compute_tide must fail-fast."""
    cell = _cell()
    pts = [_point(conc=4, product=100.0)]
    rf = lambda *a, **kw: None
    with pytest.raises(ValueError, match="floor"):
        compute_tide({cell: pts}, broken_floor=0, roofline=rf)