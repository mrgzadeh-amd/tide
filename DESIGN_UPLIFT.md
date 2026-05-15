# TIDE Uplift — Design

**A direct, weighted, capped, regression-aware uplift on top of TIDE.**

`tide.score` answers the question *"how fast is this system in absolute
terms?"*. `tide.uplift` (this module) answers a different one: *"did the
next release improve over a baseline, honestly, with no easy way to game
low-interactivity wins?"*.

The two are complementary. Use `compute_tide` for product/hardware
comparisons (one absolute headline per system). Use `compute_uplift` for
release / commit gating, agent reward signals, and regression detection
(one percentage per release).

## Motivation

The existing `compare_inferencex.py` script reports the ratio of two
absolute TIDE headlines. That works, but two structural properties of the
core TIDE rollup translate into known failure modes when the metric is used
to *drive* engineering work:

1. **Equal regime weighting.** TIDE takes a plain geomean across the four
   concurrency regimes, so a 4× improvement on R1 (concurrency 1–4) cancels
   a 0.5× collapse on R4 (concurrency 65–256) symmetrically. R4 carries
   far more production token-load than R1, so the metric does not match
   what engineering actually wants to optimise.
2. **No upper cap.** A single fixed/broken cell can balloon a model's
   per-cell score (the published MI355X data shows per-model headlines
   spanning 119 → 132,432 — three orders of magnitude). One outlier cell
   can dominate the headline.

`tide.uplift` plugs both holes without changing how TIDE itself is
computed. The recipe is:

```
S_cell  = PROD_i  [ clip(r_i, cap_lo, cap_hi) ] ** w_i,    SUM_i w_i = 1
S_global = PROD_c  S_c ** u_c
Headline (%) = ( S_global - 1 ) * 100
```

with `r_{i,c}` the candidate-over-baseline geomean ratio for the i-th of
8 slots (4 regimes × 2 phases) in cell c.

## Three design choices

### (a) Geomean of ratios, no clip at zero

A 0.91× slot offsets a 1.10× slot exactly (1.10 × 0.91 = 1.001), so
regressions are visible. Compare with the original spec (and with TIDE in
ratio form), where the absolute headline only goes down if the geomean
itself goes down — by which point a single bad cell may already have
pulled it past the noise floor.

### (b) Production-weighted slots

Weights are proportional to the **concurrency span** each regime covers
— a stand-in for token-share. Defaults sum to 1.0:

| Regime  | Span | Default weight | Per phase (50/50) |
|---------|-----:|---------------:|------------------:|
| R1 (1-4)    |   4 |  1.56% | 0.78% |
| R2 (5-16)   |  12 |  4.69% | 2.34% |
| R3 (17-64)  |  48 | 18.75% | 9.38% |
| R4 (65-256) | 192 | 75.00% | 37.50% |

Caller can override via `slot_weights={(phase, regime): weight}`. Recommended
replacements when the data is available:

- **Token-share** — fraction of total tokens served from each regime.
- **GPU-hour** — fraction of GPU-hours spent at concurrencies in each regime.
- **SLA-weighted cells** — `cell_weights` proportional to revenue / SLA exposure.

### (c) Ratio cap `[cap_lo, cap_hi]`

Default `[0.5, 2.0]`. Any single slot ratio is clipped before the geomean.
Stops a 4× R1 spike (gaming attempt) or a 14× "fixed broken cell" from
dictating the headline. Symmetric on the lower side: a 0.3× collapse in
one slot is also bounded at 0.5×, so the headline does not jump around
with single-cell noise.

The cap and the regressed-slot guardrail (below) are independent: a slot
clipped to 0.5× is still counted as regressed.

## Three guardrails reported alongside the headline

1. `min_c S_c` — the worst cell. Release blocker if `< 0.95`.
2. Count of slots with `r < 0.95` — catches cherry-picking (many small
   regressions hidden by a few big wins).
3. Per-slot drilldown `G_i = exp(SUM_c u_c * ln r_{i,c})` for each
   `(phase, regime)` — answers "where did the headline come from?".

These three numbers + the headline form the four-number reporting contract
that `scripts/uplift_inferencex.py` emits by default.

## Numerical verification

The same six scenarios are encoded in `tests/test_uplift.py` and produce
the headline numbers below. Each scenario is applied to a synthetic
baseline cell with

```
PF [12000, 18000, 24000, 30000]   (concurrencies 2, 8, 32, 128)
DC [ 5000,  7500, 10000, 14000]
```

| Scenario | Description                              | Original `max(.,0)` mean | Unweighted geomean | **uplift (proposed)** | # slots regressed |
|---------:|:------------------------------------------|------------------------:|-------------------:|----------------------:|------------------:|
| A        | +20 % everywhere                         |               +20.00 % |           +20.00 % |          **+20.00 %** | 0 |
| B        | 4× R1, flat R2/R3, 0.5× R4 (gaming)      |               +75.00 % |           +18.92 % |          **−39.89 %** | 2 |
| C        | Prefill +50 %, Decode +10 %              |               +30.00 % |           +28.45 % |          **+28.45 %** | 0 |
| D        | +30 % on 7 slots, −10 % on Decode-R4     |               +26.25 % |           +24.16 % |          **+13.25 %** | 1 |
| D'       | Same regression but on Decode-R1         |               +26.25 % |           +24.16 % |          **+29.63 %** | 1 |
| E        | Fix broken cell (Decode-R4 = 14×)        |              +162.50 % |           +39.08 % |          **+29.68 %** | 0 |

The two structural failure modes in the headline rows of B and D/D'
correspond to the two design choices in (b) and (c):

- **B** is the gaming test. Every prior rollup credits the agent for
  trading R4 throughput for an R1 spike. The proposed score returns a
  large negative because R4 carries 75% of the weight and the spike is
  capped at 2×.
- **D vs D'** is the location-sensitivity test. The original method gives
  the same answer for both. The proposed score gives +13.25% when the
  regression sits on the highest-traffic slot and +29.63% when it sits on
  the lowest-traffic slot — and in both cases the regressed-slot guardrail
  flags it for human review.

## Why not just modify `compute_tide`?

Two reasons:

1. The existing TIDE absolute number is the right thing for product /
   hardware comparison. Changing its rollup would break that use-case.
2. Uplift needs a **baseline**. TIDE does not. Mixing the two would force
   every TIDE call to take a baseline argument it does not need.

A future cleanup could share the regime-weighting choice between the two
modules — see "Recommended hybrid" in the comparison report.
