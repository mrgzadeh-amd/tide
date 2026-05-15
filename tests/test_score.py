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
    Phase,
    compute_tide,
    compute_tide_both,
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


def _point(
    conc: int,
    product: float,
    *,
    prefill_product: float | None = None,
) -> OperatingPoint:
    """A point with throughput × interactivity = product (split evenly for convenience).

    If prefill_product is None, both phases get the same product — convenient
    for tests that only care about one phase's behavior.
    """
    if prefill_product is None:
        prefill_product = product
    decode_root = math.sqrt(product)
    prefill_root = math.sqrt(prefill_product)
    return OperatingPoint(
        concurrency=conc,
        decode_throughput_per_gpu=decode_root,
        decode_interactivity=decode_root,
        prefill_throughput_per_gpu=prefill_root,
        prefill_interactivity=prefill_root,
    )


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
    a_by_conc = {p.concurrency: p.product(Phase.DECODE) for p in a_i[cell_a]}
    b_by_conc = {p.concurrency: p.product(Phase.DECODE) for p in b_i[cell_a]}
    assert math.isclose(a_by_conc[4], 100, rel_tol=1e-9)
    assert math.isclose(b_by_conc[4], 150, rel_tol=1e-9)


def test_intersect_drops_cells_with_no_shared_concs():
    cell = _cell()
    old = {cell: [_point(4, 100)]}
    new = {cell: [_point(8, 200)]}
    a_i, b_i = intersect_measurements(old, new)
    assert a_i == {}
    assert b_i == {}


# ---------- regime-imbalance scenarios ----------
#
# These tests showcase TIDE's behavior when changes are concentrated in one
# or a few concurrency regimes — the cases where the headline number alone
# could be misleading and the per-regime/per-model diagnostics matter most.


def _four_regime_cell(
    r1: float, r2: float, r3: float, r4: float, *, model: str = "m1"
) -> tuple[Cell, list[OperatingPoint]]:
    """Build a cell with one point per regime, using the given products."""
    cell = _cell(model=model)
    pts = [
        _point(conc=4, product=r1),    # R1
        _point(conc=8, product=r2),    # R2
        _point(conc=32, product=r3),   # R3
        _point(conc=128, product=r4),  # R4
    ]
    return cell, pts


def test_outsized_single_regime_gain_is_damped_at_headline():
    """A 100x win in just R4, others flat, should NOT yield a 100x headline.

    Real-world analog: a heavy-batch kernel optimization that drastically lifts
    throughput at conc 128+ but doesn't move interactive performance. The
    headline gets a ~3.16x bump (= 100^(1/4)), the diagnostic R4 vector shows
    the true 100x, and the user can see immediately where the gain came from.
    """
    cell_old, pts_old = _four_regime_cell(100.0, 100.0, 100.0, 100.0)
    cell_new, pts_new = _four_regime_cell(100.0, 100.0, 100.0, 10_000.0)

    r_old = compute_tide({cell_old: pts_old}, broken_floor=0)
    r_new = compute_tide({cell_new: pts_new}, broken_floor=0)

    # Headline: geomean(100, 100, 100, 10000) ^ 1 = 10**(2+2+2+4 / 4) = 10**2.5
    expected_headline = 10 ** 2.5
    assert math.isclose(r_new.headline, expected_headline, rel_tol=1e-9)
    headline_ratio = r_new.headline / r_old.headline
    assert math.isclose(headline_ratio, 10 ** 0.5, rel_tol=1e-9)  # ~3.16x

    # Per-regime vector shows the truth
    assert math.isclose(r_new.regime_scores[3] / r_old.regime_scores[3],
                        100.0, rel_tol=1e-9)
    for r in (0, 1, 2):
        assert math.isclose(r_new.regime_scores[r] / r_old.regime_scores[r],
                            1.0, rel_tol=1e-9)


def test_single_regime_regression_can_be_hidden_in_flat_headline():
    """R1-R3 each improve 2x, R4 regresses 16x — headline stays flat.

    Real-world analog: a scheduler rewrite that helps interactive and moderate
    batch but tanks heavy-batch. Headline geomean is ~unchanged. Without the
    R4 diagnostic, the regression is invisible.
    """
    cell_old, pts_old = _four_regime_cell(200.0, 200.0, 200.0, 200.0)
    # R1-R3 doubled to 400; R4 cut to 12.5 (16x regression)
    cell_new, pts_new = _four_regime_cell(400.0, 400.0, 400.0, 12.5)

    r_old = compute_tide({cell_old: pts_old}, broken_floor=0)
    r_new = compute_tide({cell_new: pts_new}, broken_floor=0)

    # geomean(400, 400, 400, 12.5) = (400^3 * 12.5)^(1/4) = (8e8)^0.25 ≈ 168.18
    # Old geomean = 200. Ratio ≈ 0.84 — the headline looks like a mild regression.
    # If you only saw 0.84, you'd miss BOTH the 2x wins and the 16x loss.
    expected_new = (400.0 ** 3 * 12.5) ** 0.25
    assert math.isclose(r_new.headline, expected_new, rel_tol=1e-9)

    # The regime vector tells the real story
    assert math.isclose(r_new.regime_scores[0] / r_old.regime_scores[0], 2.0, rel_tol=1e-9)
    assert math.isclose(r_new.regime_scores[1] / r_old.regime_scores[1], 2.0, rel_tol=1e-9)
    assert math.isclose(r_new.regime_scores[2] / r_old.regime_scores[2], 2.0, rel_tol=1e-9)
    assert math.isclose(r_new.regime_scores[3] / r_old.regime_scores[3], 0.0625, rel_tol=1e-9)


def test_per_model_breakdown_exposes_offsetting_changes_across_models():
    """One model regresses 4x, two others improve 2x. Headline barely moves.

    Real-world analog: a framework upgrade that helps most models but breaks
    one. Headline is mildly positive (geomean of 0.25, 2, 2 ≈ 1.0). Per-model
    breakdown immediately shows model A as the regressing party.
    """
    # Each model: one cell, one regime (R1) for simplicity
    def one_point_cell(model: str, value: float) -> tuple[Cell, list[OperatingPoint]]:
        return _cell(model=model), [_point(conc=4, product=value)]

    old: dict[Cell, list[OperatingPoint]] = {}
    new: dict[Cell, list[OperatingPoint]] = {}
    for m in ["A", "B", "C"]:
        c_old, p_old = one_point_cell(m, 100.0)
        c_new, p_new = one_point_cell(m, 25.0 if m == "A" else 200.0)
        old[c_old] = p_old
        new[c_new] = p_new

    r_old = compute_tide(old, broken_floor=0)
    r_new = compute_tide(new, broken_floor=0)

    # Headline: geomean(0.25, 2, 2) of the ratios = (0.25 * 2 * 2) ** (1/3) = 1.0
    assert math.isclose(r_new.headline / r_old.headline, 1.0, rel_tol=1e-9)

    # Per-model: A regressed, B and C improved
    assert math.isclose(r_new.per_model_scores["A"] / r_old.per_model_scores["A"],
                        0.25, rel_tol=1e-9)
    assert math.isclose(r_new.per_model_scores["B"] / r_old.per_model_scores["B"],
                        2.0, rel_tol=1e-9)
    assert math.isclose(r_new.per_model_scores["C"] / r_old.per_model_scores["C"],
                        2.0, rel_tol=1e-9)


def test_coverage_expansion_inflates_uncomparable_score_without_intersection():
    """New sweep adds R4 coverage. Naive comparison reads as improvement.

    Real-world analog: the new InferenceX snapshot extended concurrency to
    256 for a config that previously stopped at 64. Without coverage
    intersection, the cell score jumps from 100 to ~316 just because more
    high-concurrency data is included. With intersection, the comparison is
    restricted to the (cell, conc) points present in BOTH runs, and the
    inflation vanishes.
    """
    cell = _cell()
    # Baseline: only R1-R3 swept, all 100
    old = {cell: [
        _point(conc=4, product=100.0),   # R1
        _point(conc=8, product=100.0),   # R2
        _point(conc=32, product=100.0),  # R3
    ]}
    # New: R1-R3 still 100, R4 added with a high value
    new = {cell: [
        _point(conc=4, product=100.0),
        _point(conc=8, product=100.0),
        _point(conc=32, product=100.0),
        _point(conc=128, product=10_000.0),  # newly-swept R4
    ]}

    # WITHOUT intersection: inflated
    r_old_naive = compute_tide(old, broken_floor=0)
    r_new_naive = compute_tide(new, broken_floor=0)
    # Old cell-score = geomean(100, 100, 100) = 100
    # New cell-score = geomean(100, 100, 100, 10000) = 10**2.5
    naive_ratio = r_new_naive.headline / r_old_naive.headline
    assert math.isclose(naive_ratio, 10 ** 0.5, rel_tol=1e-9)  # spurious 3.16x

    # WITH intersection: restricted to common (cell, conc) points
    old_i, new_i = intersect_measurements(old, new)
    r_old_int = compute_tide(old_i, broken_floor=0)
    r_new_int = compute_tide(new_i, broken_floor=0)
    intersected_ratio = r_new_int.headline / r_old_int.headline
    assert math.isclose(intersected_ratio, 1.0, rel_tol=1e-9)  # no spurious gain


def test_broken_regime_floored_out_does_not_pull_down_headline():
    """A regime where every point is below the broken floor is treated as
    "regime not measured" — it gets excluded rather than dragging the geomean.

    Real-world analog: dsv4 sglang-fp8 on mi355x reported throughputs around
    0.1 (clearly broken). Without the floor, the cell score collapses toward
    zero. With the floor, the bad regime is dropped and the surviving regimes
    score normally, with the dropped regime reported as a coverage signal
    (cells_excluded count).
    """
    cell = _cell()
    pts = [
        _point(conc=4, product=100.0),   # R1: working
        _point(conc=8, product=400.0),   # R2: working
        _point(conc=32, product=1600.0), # R3: working
        _point(conc=128, product=0.5),   # R4: broken (< floor=5)
    ]

    r = compute_tide({cell: pts}, broken_floor=5.0)
    # Only R1-R3 survive: geomean(100, 400, 1600) = (100*400*1600)^(1/3) = (6.4e7)^(1/3) = 400
    assert math.isclose(r.headline, 400.0, rel_tol=1e-9)
    # R4 is absent from the regime vector
    assert 3 not in r.regime_scores
    # Cell still counts as used (had ≥1 surviving regime)
    assert r.cells_used == 1


def test_geomean_damping_scales_with_regime_count():
    """A k-fold gain in a single regime moves the headline by k^(1/N_regimes).

    This is the design property that makes TIDE robust to "hero result"
    optimizations that only help one operating point. The damping is by
    design — diagnostics expose the raw win for inspection.
    """
    cell_old, pts_old = _four_regime_cell(100.0, 100.0, 100.0, 100.0)
    # 16x gain in just R1 only
    cell_new, pts_new = _four_regime_cell(1600.0, 100.0, 100.0, 100.0)

    r_old = compute_tide({cell_old: pts_old}, broken_floor=0)
    r_new = compute_tide({cell_new: pts_new}, broken_floor=0)

    # 16x in one of 4 regimes → headline moves by 16^(1/4) = 2x
    assert math.isclose(r_new.headline / r_old.headline, 16 ** 0.25, rel_tol=1e-9)
    # The R1 vector reports the full 16x
    assert math.isclose(r_new.regime_scores[0] / r_old.regime_scores[0], 16.0, rel_tol=1e-9)


# ---------- prefill phase ----------
#
# Decode TIDE captures steady-state token generation. Prefill TIDE captures
# first-token / context-processing throughput separately. They are reported
# as parallel numbers — a change can move one without moving the other.


def test_decode_and_prefill_phases_are_scored_independently():
    """A point with decode product=100 and prefill product=10000 should yield
    headline=100 under DECODE and headline=10000 under PREFILL — same data,
    two answers.
    """
    cell = _cell()
    p = _point(conc=4, product=100.0, prefill_product=10_000.0)
    measurements = {cell: [p]}

    decode = compute_tide(measurements, phase=Phase.DECODE, broken_floor=0)
    prefill = compute_tide(measurements, phase=Phase.PREFILL, broken_floor=0)

    assert decode.phase == Phase.DECODE
    assert prefill.phase == Phase.PREFILL
    assert math.isclose(decode.headline, 100.0, rel_tol=1e-9)
    assert math.isclose(prefill.headline, 10_000.0, rel_tol=1e-9)


def test_prefill_gain_does_not_move_decode_headline():
    """A kernel update that doubles prefill throughput without touching decode
    should leave Decode TIDE unchanged and double Prefill TIDE.

    Real-world analog: a paged-attention prefill kernel optimization that
    helps TTFT but doesn't affect steady-state decode performance.
    """
    cell = _cell()
    pts_old = [_point(conc=c, product=100.0, prefill_product=400.0)
               for c in (4, 8, 32, 128)]
    pts_new = [_point(conc=c, product=100.0, prefill_product=1600.0)  # 4x prefill
               for c in (4, 8, 32, 128)]

    decode_old, prefill_old = compute_tide_both({cell: pts_old}, broken_floor=0)
    decode_new, prefill_new = compute_tide_both({cell: pts_new}, broken_floor=0)

    # Decode unchanged
    assert math.isclose(decode_new.headline / decode_old.headline, 1.0, rel_tol=1e-9)
    # Prefill quadrupled
    assert math.isclose(prefill_new.headline / prefill_old.headline, 4.0, rel_tol=1e-9)


def test_decode_regression_with_prefill_gain_shows_in_separate_headlines():
    """A change that trades decode for prefill (e.g. larger prefill batches
    that hurt decode interactivity) shows movement in OPPOSITE directions —
    impossible to detect with a single combined number.
    """
    cell = _cell()
    pts_old = [_point(conc=c, product=400.0, prefill_product=400.0)
               for c in (4, 8, 32, 128)]
    # Decode halved, prefill doubled
    pts_new = [_point(conc=c, product=200.0, prefill_product=800.0)
               for c in (4, 8, 32, 128)]

    decode_old, prefill_old = compute_tide_both({cell: pts_old}, broken_floor=0)
    decode_new, prefill_new = compute_tide_both({cell: pts_new}, broken_floor=0)

    assert math.isclose(decode_new.headline / decode_old.headline, 0.5, rel_tol=1e-9)
    assert math.isclose(prefill_new.headline / prefill_old.headline, 2.0, rel_tol=1e-9)


def test_prefill_broken_floor_excludes_zero_prefill_data():
    """When the loader couldn't extract prefill metrics (encoded as 0.0), the
    broken_floor should exclude those points from the prefill score while
    leaving the decode score unaffected.
    """
    cell = _cell()
    # All four concs have decode data; only two have prefill data
    pts = [
        OperatingPoint(concurrency=4,
                       decode_throughput_per_gpu=10, decode_interactivity=10,
                       prefill_throughput_per_gpu=0, prefill_interactivity=0),
        OperatingPoint(concurrency=8,
                       decode_throughput_per_gpu=20, decode_interactivity=10,
                       prefill_throughput_per_gpu=30, prefill_interactivity=30),
        OperatingPoint(concurrency=32,
                       decode_throughput_per_gpu=30, decode_interactivity=10,
                       prefill_throughput_per_gpu=40, prefill_interactivity=40),
        OperatingPoint(concurrency=128,
                       decode_throughput_per_gpu=40, decode_interactivity=10,
                       prefill_throughput_per_gpu=0, prefill_interactivity=0),
    ]

    decode = compute_tide({cell: pts}, phase=Phase.DECODE, broken_floor=5.0)
    prefill = compute_tide({cell: pts}, phase=Phase.PREFILL, broken_floor=5.0)

    # Decode: all four regimes survive
    assert set(decode.regime_scores) == {0, 1, 2, 3}
    # Prefill: only R2 (conc=8) and R3 (conc=32) survive
    assert set(prefill.regime_scores) == {1, 2}


def test_compute_tide_both_returns_paired_results():
    """compute_tide_both is the convenience entry point; it should return the
    same numbers as calling compute_tide twice with explicit phases.
    """
    cell = _cell()
    pts = [_point(conc=c, product=100.0 * c, prefill_product=200.0 * c)
           for c in (4, 8, 32, 128)]
    measurements = {cell: pts}

    decode_solo = compute_tide(measurements, phase=Phase.DECODE, broken_floor=0)
    prefill_solo = compute_tide(measurements, phase=Phase.PREFILL, broken_floor=0)
    decode_pair, prefill_pair = compute_tide_both(measurements, broken_floor=0)

    assert math.isclose(decode_solo.headline, decode_pair.headline, rel_tol=1e-12)
    assert math.isclose(prefill_solo.headline, prefill_pair.headline, rel_tol=1e-12)
    assert decode_pair.phase == Phase.DECODE
    assert prefill_pair.phase == Phase.PREFILL


def test_prefill_uses_correct_metric_combination():
    """Sanity check the formula: prefill product = prefill_throughput_per_gpu
    × prefill_interactivity (= input_tput/GPU × ISL/TTFT).
    """
    op = OperatingPoint(
        concurrency=4,
        decode_throughput_per_gpu=100,    # would give decode product = 100 × 5
        decode_interactivity=5,
        prefill_throughput_per_gpu=200,   # prefill product = 200 × 7
        prefill_interactivity=7,
    )
    assert math.isclose(op.product(Phase.DECODE), 100 * 5, rel_tol=1e-12)
    assert math.isclose(op.product(Phase.PREFILL), 200 * 7, rel_tol=1e-12)
