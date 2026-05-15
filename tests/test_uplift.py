"""Tests for tide.uplift using the synthetic scenarios from DESIGN_UPLIFT.md.

The same six scenarios (A, B, C, D, D', E) are used in the design doc to
demonstrate that the weighted-capped geomean (a) credits honest broad
improvements, (b) punishes low-interactivity hill-climbing, (c) credits
real envelope shifts, (d) makes regressions on high-traffic slots cost
the headline, (d') tolerates regressions on low-traffic slots while
still flagging them via the guardrail, and (e) bounds the influence of
a single fixed/broken cell.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tide.score import Cell, OperatingPoint, Phase
from tide.uplift import (
    DEFAULT_CAP_HI,
    DEFAULT_CAP_LO,
    DEFAULT_REGIME_WEIGHT,
    UpliftResult,
    compute_uplift,
    compute_uplift_phase,
    default_slot_weights,
)


# ---------- helpers ----------

# Baseline values mirror DESIGN_UPLIFT.md:
#   PF [12000, 18000, 24000, 30000]
#   DC [ 5000,  7500, 10000, 14000]
# One concurrency in each regime so each cell gives 4 points and 8 slots.
BASE_PF = [12_000.0, 18_000.0, 24_000.0, 30_000.0]
BASE_DC = [5_000.0, 7_500.0, 10_000.0, 14_000.0]
CONCS = [2, 8, 32, 128]


def _cell(model: str = "m1", tp: int = 4, isl: int = 1024, osl: int = 1024) -> Cell:
    return Cell(
        model=model,
        framework="vllm",
        precision="fp8",
        tensor_parallel=tp,
        isl=isl,
        osl=osl,
    )


def _ops(pf: list[float], dc: list[float]) -> list[OperatingPoint]:
    """Operating points whose products equal pf[i] (prefill) / dc[i] (decode)."""
    out: list[OperatingPoint] = []
    for c, p, d in zip(CONCS, pf, dc):
        out.append(
            OperatingPoint(
                concurrency=c,
                decode_throughput_per_gpu=d,
                decode_interactivity=1.0,
                prefill_throughput_per_gpu=p,
                prefill_interactivity=1.0,
            )
        )
    return out


def _baseline() -> dict[Cell, list[OperatingPoint]]:
    return {_cell(): _ops(BASE_PF, BASE_DC)}


def _scaled(pf_ratios: list[float], dc_ratios: list[float]) -> dict[Cell, list[OperatingPoint]]:
    return {
        _cell(): _ops(
            [b * r for b, r in zip(BASE_PF, pf_ratios)],
            [b * r for b, r in zip(BASE_DC, dc_ratios)],
        )
    }


# ---------- defaults ----------


def test_default_slot_weights_sum_to_one():
    w = default_slot_weights()
    assert math.isclose(sum(w.values()), 1.0)


def test_default_slot_weights_shape():
    w = default_slot_weights()
    assert w[(Phase.DECODE, 3)] == pytest.approx(0.375)
    assert w[(Phase.PREFILL, 3)] == pytest.approx(0.375)
    assert w[(Phase.DECODE, 0)] == pytest.approx(0.5 * 4 / 256)


def test_default_caps():
    assert DEFAULT_CAP_LO == 0.5
    assert DEFAULT_CAP_HI == 2.0


def test_default_regime_weights_match_concurrency_span():
    assert DEFAULT_REGIME_WEIGHT == pytest.approx(
        (4 / 256, 12 / 256, 48 / 256, 192 / 256)
    )


# ---------- six scenarios from DESIGN_UPLIFT.md ----------


def test_scenario_A_uniform_20pct():
    """+20% everywhere -> +20.00%, no regressed slots."""
    res = compute_uplift(
        _baseline(),
        _scaled([1.2] * 4, [1.2] * 4),
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(20.0, abs=0.01)
    assert res.n_slots_total == 8
    assert res.n_slots_regressed == 0


def test_scenario_B_R1_gaming():
    """4x R1, flat R2/R3, 0.5x R4. The proposed score returns -39.89%."""
    res = compute_uplift(
        _baseline(),
        _scaled([4.0, 1.0, 1.0, 0.5], [4.0, 1.0, 1.0, 0.5]),
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(-39.89, abs=0.05)
    assert res.n_slots_regressed == 2  # PF R4 and DC R4 below threshold


def test_scenario_C_envelope_shift():
    """PF +50%, DC +10%. Genuine envelope move -> +28.45%."""
    res = compute_uplift(
        _baseline(),
        _scaled([1.5] * 4, [1.1] * 4),
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(28.45, abs=0.05)
    assert res.n_slots_regressed == 0


def test_scenario_D_regression_high_traffic():
    """7 wins +30%, -10% on Decode-R4 -> +13.25% (regression on 37.5%
    weight slot)."""
    res = compute_uplift(
        _baseline(),
        _scaled([1.3] * 4, [1.3, 1.3, 1.3, 0.9]),
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(13.25, abs=0.05)
    assert res.n_slots_regressed == 1


def test_scenario_Dprime_regression_low_traffic():
    """Same -10% but on Decode-R1 -> +29.63%."""
    res = compute_uplift(
        _baseline(),
        _scaled([1.3] * 4, [0.9, 1.3, 1.3, 1.3]),
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(29.63, abs=0.05)
    assert res.n_slots_regressed == 1


def test_scenario_E_fixing_broken_cell():
    """Decode-R4 14x improvement, capped at 2.0 -> +29.68%."""
    res = compute_uplift(
        _baseline(),
        _scaled([1.0] * 4, [1.0, 1.0, 1.0, 14.0]),
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(29.68, abs=0.05)
    assert res.n_slots_regressed == 0


# ---------- guardrails ----------


def test_worst_cell_picks_minimum_score():
    """A second cell that regressed should be reported as worst_cell."""
    cell_good = _cell(model="m1")
    cell_bad = _cell(model="m2")
    base = {
        cell_good: _ops(BASE_PF, BASE_DC),
        cell_bad: _ops(BASE_PF, BASE_DC),
    }
    cand = {
        cell_good: _ops([b * 1.10 for b in BASE_PF], [b * 1.10 for b in BASE_DC]),
        cell_bad: _ops([b * 0.80 for b in BASE_PF], [b * 0.80 for b in BASE_DC]),
    }
    res = compute_uplift(base, cand, broken_floor=0.0)
    assert res.worst_cell == cell_bad
    assert res.worst_cell_score == pytest.approx(0.80, abs=0.01)
    # 8 slots in each of 2 cells, all 8 in the bad cell are regressed.
    assert res.n_slots_total == 16
    assert res.n_slots_regressed == 8


def test_per_slot_drilldown_returns_eight_keys():
    """slot_uplift_pct contains one entry per (phase, regime) covered."""
    res = compute_uplift(
        _baseline(),
        _scaled([1.2] * 4, [1.2] * 4),
        broken_floor=0.0,
    )
    assert set(res.slot_uplift_pct) == {
        (phase, r) for phase in (Phase.PREFILL, Phase.DECODE) for r in range(4)
    }
    for v in res.slot_uplift_pct.values():
        assert v == pytest.approx(20.0, abs=0.01)


# ---------- intersection / coverage ----------


def test_intersection_drops_concurrencies_only_in_one_side():
    cell = _cell()
    # Baseline has the full 4-point sweep.
    base = {cell: _ops(BASE_PF, BASE_DC)}
    # Candidate is missing the R4 point, so only 3 regimes overlap.
    cand_pts = _ops(BASE_PF, BASE_DC)[:3]
    cand = {cell: cand_pts}
    res = compute_uplift(base, cand, broken_floor=0.0)
    # 3 regimes x 2 phases = 6 slots remain.
    assert res.n_slots_total == 6


def test_no_overlap_raises():
    base = {_cell(model="m1"): _ops(BASE_PF, BASE_DC)}
    cand = {_cell(model="m2"): _ops(BASE_PF, BASE_DC)}
    with pytest.raises(ValueError, match="no .* coverage"):
        compute_uplift(base, cand, broken_floor=0.0)


def test_invalid_caps_raise():
    with pytest.raises(ValueError, match="cap"):
        compute_uplift(
            _baseline(), _scaled([1.0] * 4, [1.0] * 4),
            broken_floor=0.0, cap_lo=2.0, cap_hi=1.0,
        )


# ---------- compute_uplift_phase ----------


def test_compute_uplift_phase_decode_only():
    """Decode-only phase scoring uses 4 slots / cell."""
    res = compute_uplift_phase(
        _baseline(),
        _scaled([1.0] * 4, [1.2] * 4),
        phase=Phase.DECODE,
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(20.0, abs=0.01)
    assert res.n_slots_total == 4
    assert all(p == Phase.DECODE for (p, _) in res.slot_uplift_pct)


def test_compute_uplift_phase_prefill_only():
    res = compute_uplift_phase(
        _baseline(),
        _scaled([1.5] * 4, [1.0] * 4),
        phase=Phase.PREFILL,
        broken_floor=0.0,
    )
    assert res.headline_uplift_pct == pytest.approx(50.0, abs=0.01)
    assert all(p == Phase.PREFILL for (p, _) in res.slot_uplift_pct)


# ---------- algebraic identities ----------


def test_baseline_against_itself_is_zero():
    res = compute_uplift(_baseline(), _baseline(), broken_floor=0.0)
    assert res.headline_uplift_pct == pytest.approx(0.0, abs=1e-9)
    assert res.s_global == pytest.approx(1.0, abs=1e-9)
    assert res.n_slots_regressed == 0


def test_uniform_scale_returns_scale_minus_one():
    """If every slot is multiplied by k, the headline returns (k - 1) * 100."""
    for k in (0.7, 1.0, 1.5):
        res = compute_uplift(
            _baseline(),
            _scaled([k] * 4, [k] * 4),
            broken_floor=0.0,
            cap_lo=0.5, cap_hi=2.0,
        )
        assert res.headline_uplift_pct == pytest.approx((k - 1.0) * 100.0, abs=0.01)


def test_custom_cell_weights_are_normalised():
    cell_a = _cell(model="ma")
    cell_b = _cell(model="mb")
    base = {
        cell_a: _ops(BASE_PF, BASE_DC),
        cell_b: _ops(BASE_PF, BASE_DC),
    }
    cand = {
        cell_a: _ops([b * 1.10 for b in BASE_PF], [b * 1.10 for b in BASE_DC]),
        cell_b: _ops([b * 1.30 for b in BASE_PF], [b * 1.30 for b in BASE_DC]),
    }
    # Heavily weight cell_b: headline should approach +30%.
    res = compute_uplift(
        base, cand,
        broken_floor=0.0,
        cell_weights={cell_a: 0.01, cell_b: 0.99},
    )
    assert res.headline_uplift_pct == pytest.approx(29.8, abs=0.2)
