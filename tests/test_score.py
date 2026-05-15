"""Tests for tide.score using synthetic measurements."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tide.score import (
    REGIMES,
    Cell,
    OperatingPoint,
    compute_tide,
    intersect_measurements,
    regime_of,
)


def _cell(model: str = "m1", tp: int = 4, isl: int = 1024, osl: int = 1024) -> Cell:
    return Cell(
        model=model,
        framework="vllm",
        precision="fp8",
        tensor_parallel=tp,
        isl=isl,
        osl=osl,
    )


def _point(conc: int, product: float) -> OperatingPoint:
    """A point with T/G * intvty = product, split evenly for convenience."""
    root = math.sqrt(product)
    return OperatingPoint(concurrency=conc, throughput_per_gpu=root, interactivity=root)


# ---------- regime_of ----------


def test_regime_boundaries():
    assert regime_of(1) == 0
    assert regime_of(4) == 0
    assert regime_of(5) == 1
    assert regime_of(16) == 1
    assert regime_of(17) == 2
    assert regime_of(64) == 2
    assert regime_of(65) == 3
    assert regime_of(256) == 3


def test_regime_out_of_range():
    assert regime_of(0) is None
    assert regime_of(257) is None
    assert regime_of(1024) is None


def test_regimes_disjoint_and_cover_powers_of_two():
    """Every power-of-2 conc in 1..256 lands in exactly one regime."""
    for c in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        regimes = [i for i, (lo, hi) in enumerate(REGIMES) if lo <= c <= hi]
        assert len(regimes) == 1, f"conc={c} in regimes {regimes}"


# ---------- compute_tide: trivial cases ----------


def test_single_cell_single_point():
    """One point: TIDE equals its product (geomean of one value)."""
    measurements = {_cell(): [_point(conc=4, product=100.0)]}
    r = compute_tide(measurements, broken_floor=0)
    assert math.isclose(r.headline, 100.0, rel_tol=1e-9)
    assert r.cells_used == 1
    assert set(r.regime_scores) == {0}
    assert math.isclose(r.regime_scores[0], 100.0, rel_tol=1e-9)


def test_constant_product_is_invariant():
    """All points have the same product → TIDE equals that product."""
    pts = [
        _point(conc=4, product=200.0),
        _point(conc=8, product=200.0),
        _point(conc=32, product=200.0),
        _point(conc=128, product=200.0),
    ]
    measurements = {_cell(): pts}
    r = compute_tide(measurements, broken_floor=0)
    assert math.isclose(r.headline, 200.0, rel_tol=1e-9)
    # All four regimes populated, all equal
    assert len(r.regime_scores) == 4
    for s in r.regime_scores.values():
        assert math.isclose(s, 200.0, rel_tol=1e-9)


def test_empty_measurements_raises():
    with pytest.raises(ValueError, match="empty"):
        compute_tide({})


def test_all_below_floor_raises():
    measurements = {_cell(): [_point(conc=4, product=1.0)]}
    with pytest.raises(ValueError, match="floor"):
        compute_tide(measurements, broken_floor=5.0)


# ---------- compute_tide: aggregation properties ----------


def test_models_weighted_equally():
    """gptoss-style large model + small model → geomean, not arithmetic mean."""
    measurements = {
        _cell(model="big"): [_point(conc=4, product=100_000.0)],
        _cell(model="small"): [_point(conc=4, product=100.0)],
    }
    r = compute_tide(measurements, broken_floor=0)
    # geomean(100000, 100) = sqrt(10_000_000) ≈ 3162
    assert math.isclose(r.headline, math.sqrt(100_000.0 * 100.0), rel_tol=1e-9)
    assert math.isclose(r.per_model_scores["big"], 100_000.0, rel_tol=1e-9)
    assert math.isclose(r.per_model_scores["small"], 100.0, rel_tol=1e-9)


def test_more_cells_in_one_model_does_not_skew_headline():
    """A model with more cells should not dominate the headline."""
    # model A: 4 cells, all product=100
    # model B: 1 cell, product=10000
    measurements: dict[Cell, list[OperatingPoint]] = {}
    for tp in [1, 2, 4, 8]:
        measurements[_cell(model="A", tp=tp)] = [_point(conc=4, product=100.0)]
    measurements[_cell(model="B", tp=4)] = [_point(conc=4, product=10_000.0)]

    r = compute_tide(measurements, broken_floor=0)
    # A's per-model geomean over its 4 cells is 100
    # B's per-model score is 10000
    # Headline = geomean(100, 10000) = 1000
    assert math.isclose(r.per_model_scores["A"], 100.0, rel_tol=1e-9)
    assert math.isclose(r.per_model_scores["B"], 10_000.0, rel_tol=1e-9)
    assert math.isclose(r.headline, 1000.0, rel_tol=1e-9)


def test_more_concs_in_one_regime_does_not_skew_cell_score():
    """Within a cell, regimes are geomeaned then equal-weighted across regimes."""
    # R1: 3 sample concurrencies at product=100
    # R4: 1 sample concurrency at product=10000
    cell = _cell()
    pts = [
        _point(conc=1, product=100.0),
        _point(conc=2, product=100.0),
        _point(conc=4, product=100.0),
        _point(conc=128, product=10_000.0),
    ]
    r = compute_tide({cell: pts}, broken_floor=0)
    # R1 geomean = 100, R4 geomean = 10000 → cell score = sqrt(1e6) = 1000
    assert math.isclose(r.headline, 1000.0, rel_tol=1e-9)


def test_unpopulated_regimes_dont_count():
    """Cells with only R1+R3 should geomean those two, not penalize for missing R2/R4."""
    pts = [
        _point(conc=4, product=100.0),  # R1
        _point(conc=32, product=400.0),  # R3
    ]
    r = compute_tide({_cell(): pts}, broken_floor=0)
    # Cell score = geomean(100, 400) = 200
    assert math.isclose(r.headline, 200.0, rel_tol=1e-9)
    assert set(r.regime_scores) == {0, 2}


def test_broken_floor_excludes_low_products():
    pts = [
        _point(conc=4, product=100.0),  # kept
        _point(conc=8, product=2.0),  # excluded (< 5)
        _point(conc=16, product=400.0),  # kept
    ]
    cell = _cell()
    r = compute_tide({cell: pts}, broken_floor=5.0)
    # Only conc=4 (R1) and conc=8 was filtered, conc=16 (R2)
    # R1 = 100, R2 = 400 → cell score = geomean(100, 400) = 200
    assert math.isclose(r.headline, 200.0, rel_tol=1e-9)


# ---------- intersect_measurements ----------


def test_intersect_keeps_shared_cells_and_concs():
    cell_a = _cell(model="a")
    cell_b = _cell(model="b")
    cell_c = _cell(model="c")
    old = {
        cell_a: [_point(4, 100), _point(8, 200), _point(16, 400)],
        cell_b: [_point(4, 100)],
    }
    new = {
        cell_a: [_point(4, 150), _point(8, 250)],  # conc=16 dropped
        cell_c: [_point(4, 999)],  # cell_b → cell_c
    }
    a_i, b_i = intersect_measurements(old, new)
    # Only cell_a is shared, and only conc {4, 8} survived
    assert set(a_i) == {cell_a}
    assert set(b_i) == {cell_a}
    assert sorted(p.concurrency for p in a_i[cell_a]) == [4, 8]
    assert sorted(p.concurrency for p in b_i[cell_a]) == [4, 8]
    # Values preserved correctly
    a_by_conc = {p.concurrency: p.product for p in a_i[cell_a]}
    b_by_conc = {p.concurrency: p.product for p in b_i[cell_a]}
    assert math.isclose(a_by_conc[4], 100, rel_tol=1e-9)
    assert math.isclose(b_by_conc[4], 150, rel_tol=1e-9)


def test_intersect_drops_cells_with_no_shared_concs():
    cell = _cell()
    old = {cell: [_point(4, 100)]}
    new = {cell: [_point(8, 200)]}
    a_i, b_i = intersect_measurements(old, new)
    assert a_i == {}
    assert b_i == {}
