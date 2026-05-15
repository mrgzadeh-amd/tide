# TIDE

**Throughput × Interactivity Density Envelope** — a single-number LLM
inference performance score with regime-aware diagnostics.

TIDE collapses a full concurrency × tensor-parallel × ISL/OSL × model sweep
into one comparable scalar per system. Unlike Pareto-frontier-only metrics,
every operating point contributes, so regressions anywhere in the envelope
show up. A 4-element regime vector (interactive / light-multi / moderate-batch
/ heavy-batch) accompanies the headline to tell you *where* a change moved.

## Score in one line

Two parallel scores per system, one per phase:

```
TIDE_decode  = geomean(... × ... × (output_tput_per_gpu × 1/TPOT)   )
TIDE_prefill = geomean(... × ... × (input_tput_per_gpu  × ISL/TTFT) )
```

Both apply the same hierarchical geomean: per concurrency regime → per cell →
per model → headline. Regimes are disjoint and log-uniform: R1=[1,4],
R2=[5,16], R3=[17,64], R4=[65,256].

See [DESIGN.md](DESIGN.md) (or the typeset [DESIGN.pdf](DESIGN.pdf)) for the full
rationale and alternatives considered.

## Tracking releases over time

`tide.score` answers *"how fast is this system?"*. To answer *"did this
release improve over a baseline, honestly?"* without rewarding low-
interactivity hill-climbing, use `tide.uplift`:

```python
from tide.uplift import compute_uplift

res = compute_uplift(baseline_measurements, candidate_measurements)
print(f"Uplift {res.headline_uplift_pct:+.2f}%   "
      f"(worst cell {res.worst_cell_score:.2f}, "
      f"{res.n_slots_regressed} of {res.n_slots_total} slots regressed)")
```

The rollup is a production-weighted, capped geomean of per-slot ratios
(default cap `[0.5, 2.0]`, default weights `R1=1.6%`, `R2=4.7%`,
`R3=18.8%`, `R4=75%`, split 50/50 between PREFILL and DECODE). See
[DESIGN_UPLIFT.md](DESIGN_UPLIFT.md) for the full rationale and worked
numerical examples. CLI: `scripts/uplift_inferencex.py`.

## Quickstart

Score a recent InferenceX snapshot on MI355x:

```bash
# 1. Fetch a weekly DB dump (requires `gh` authenticated)
./scripts/fetch_inferencex_dump.sh 2026-05-11 /tmp/ix-2026-05-11

# 2. Score it
./scripts/score_inferencex.py /tmp/ix-2026-05-11 --hardware mi355x
```

Output (both phases printed by default):

```
TIDE Decode: mi355x
============================================================
Coverage: 134 cells, 9 models (excluded 3 cells below floor 5)

  HEADLINE: 7,327

Regime breakdown (geomean across models):
  R1 [conc 1-4]    Interactive                   5,215
  R2 [conc 5-16]   Light multi-user              7,509
  R3 [conc 17-64]  Moderate batch               10,741
  R4 [conc 65-256] Heavy batch                  14,741

Per-model breakdown:
  gptoss120b           132,432  (15 cells)
  ...

TIDE Prefill: mi355x
============================================================
Coverage: 137 cells, 9 models (excluded 0 cells below floor 5)

  HEADLINE: 991,228

Regime breakdown (geomean across models):
  R1 [conc 1-4]    Interactive                 710,965
  R2 [conc 5-16]   Light multi-user          1,376,954
  R3 [conc 17-64]  Moderate batch            1,760,795
  R4 [conc 65-256] Heavy batch               1,842,960

Per-model breakdown:
  gptoss120b        10,149,758  (15 cells)
  ...
```

Use `--phase decode` or `--phase prefill` to score just one.

### Roofline normalization

Pass `--roofline empirical` or `--roofline analytical` to report TIDE as a
utilization percentage instead of a raw product:

```bash
./scripts/score_inferencex.py /tmp/ix --hardware mi355x --roofline empirical
```

```
TIDE Decode: mi355x  (% of roofline)
============================================================

  HEADLINE: 59.0%

Regime breakdown (geomean across models):
  R1 [conc 1-4]    Interactive                      31.9%
  R2 [conc 5-16]   Light multi-user                 60.1%
  R3 [conc 17-64]  Moderate batch                   84.6%
  R4 [conc 65-256] Heavy batch                      77.5%
```

- `empirical` — best-observed product per (cell, phase) as the ceiling.
  Free, but inflates toward 100% by construction.
- `analytical` — closed-form HBM-bound decode + FLOP-bound prefill from
  sample hardware/model tables in `tide/roofline_specs.py`. Built-in
  tables exist for MI355X and B200; numbers are approximate (refine
  against your vendor specs).

See [DESIGN.md](DESIGN.md#roofline-normalization-optional) for the formulas
and tradeoffs.

### PDF report

Add `--pdf <path>` to produce a multi-page report:

```bash
./scripts/score_inferencex.py /tmp/ix-2026-05-11 --hardware mi355x --pdf tide-mi355x.pdf
```

Three pages per phase (six total by default; phase-specific bar colors):

1. Overview — headline number + regime bar chart
2. Per-model breakdown — log-scale bar chart with headline reference line
3. Per-model × regime heatmap — diagnostic detail, empty cells show where sweep
   didn't cover the regime

`--phase decode` or `--phase prefill` produces a 3-page single-phase report.
Requires `matplotlib`.

## Comparing two snapshots

```bash
./scripts/fetch_inferencex_dump.sh 2026-03-30 /tmp/ix-old
./scripts/fetch_inferencex_dump.sh 2026-05-11 /tmp/ix-new

./scripts/compare_inferencex.py /tmp/ix-old /tmp/ix-new --hardware mi355x
```

The comparison intersects coverage on `(cell, concurrency)` before scoring,
so the ratio reflects per-config performance change, not sweep matrix
expansion. Coverage delta is reported separately.

## Using TIDE on non-InferenceX data

The scoring core (`tide/score.py`) is data-source-agnostic. Any loader that
produces `dict[Cell, list[OperatingPoint]]` can be scored:

```python
from tide import Cell, OperatingPoint, compute_tide_both

measurements = {
    Cell(model="llama70b", framework="vllm", precision="fp8",
         tensor_parallel=4, isl=1024, osl=1024): [
        OperatingPoint(
            concurrency=4,
            decode_throughput_per_gpu=120.0,    # output tokens/sec/GPU
            decode_interactivity=18.5,          # = 1/TPOT
            prefill_throughput_per_gpu=3500.0,  # input tokens/sec/GPU
            prefill_interactivity=8200.0,       # = ISL/TTFT
        ),
        # ...
    ],
    # ...
}

decode, prefill = compute_tide_both(measurements)
print(f"TIDE Decode  = {decode.headline:,.0f}")
print(f"TIDE Prefill = {prefill.headline:,.0f}")
```

Use `compute_tide(measurements, phase=Phase.DECODE)` if you only need one phase.

## Repo layout

```
tide/
  __init__.py
  score.py         # Core algorithm: regime bins, hierarchical geomean
  inferencex.py    # Loader for InferenceX-app DB dumps
  report.py        # Matplotlib PDF report renderer (optional, used by --pdf)
scripts/
  fetch_inferencex_dump.sh   # Download + extract a weekly DB dump
  score_inferencex.py        # Score one dump (supports --pdf)
  compare_inferencex.py      # Diff two dumps with coverage intersection
tests/
  test_score.py    # Synthetic-data unit tests
DESIGN.md          # Methodology, alternatives considered
LICENSE            # Apache 2.0
```

## Requirements

- Python 3.9+ (uses `statistics.geometric_mean` and `from __future__ import annotations` for forward type syntax)
- Stdlib only for the score + InferenceX adapter; `matplotlib` only if you use `--pdf`
- For the InferenceX scripts: `gh` (GitHub CLI), `unzip`

## Data source

InferenceX-app publishes weekly DB dumps at
[github.com/SemiAnalysisAI/InferenceX-app/releases](https://github.com/SemiAnalysisAI/InferenceX-app/releases).
TIDE reads `benchmark_results.json` and `configs.json` from an extracted dump;
the larger `eval_samples.json` and `server_logs.json` (multi-GB) are not needed.

## License

Apache-2.0 (matching InferenceX).
