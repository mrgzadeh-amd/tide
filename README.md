# TIDE

**Throughput × Interactivity Density Envelope** — a single-number LLM
inference performance score with regime-aware diagnostics.

TIDE collapses a full concurrency × tensor-parallel × ISL/OSL × model sweep
into one comparable scalar per system. Unlike Pareto-frontier-only metrics,
every operating point contributes, so regressions anywhere in the envelope
show up. A 4-element regime vector (interactive / light-multi / moderate-batch
/ heavy-batch) accompanies the headline to tell you *where* a change moved.

## Score in one line

```
TIDE = geomean over models of
       geomean over (framework, precision, TP, ISL/OSL) cells of
       geomean over populated concurrency regimes R1..R4 of
       geomean over concurrency points in regime of
       (output_tput_per_gpu × mean_intvty)
```

Regimes are disjoint and log-uniform: R1=[1,4], R2=[5,16], R3=[17,64], R4=[65,256].

See [DESIGN.md](DESIGN.md) (or the typeset [DESIGN.pdf](DESIGN.pdf)) for the full
rationale and alternatives considered.

## Quickstart

Score a recent InferenceX snapshot on MI355x:

```bash
# 1. Fetch a weekly DB dump (requires `gh` authenticated)
./scripts/fetch_inferencex_dump.sh 2026-05-11 /tmp/ix-2026-05-11

# 2. Score it
./scripts/score_inferencex.py /tmp/ix-2026-05-11 --hardware mi355x
```

Output:

```
TIDE Score: mi355x
============================================================
Coverage: 134 cells, 9 models (excluded 0 cells below floor)

  HEADLINE: 7,327

Regime breakdown (geomean across models):
  R1 [conc 1-4]    Interactive                   5,215
  R2 [conc 5-16]   Light multi-user              7,509
  R3 [conc 17-64]  Moderate batch               10,741
  R4 [conc 65-256] Heavy batch                  14,741

Per-model breakdown:
  gptoss120b           132,432  (15 cells)
  minimaxm2.5           23,031  (29 cells)
  ...
```

### PDF report

Add `--pdf <path>` to produce a multi-page report:

```bash
./scripts/score_inferencex.py /tmp/ix-2026-05-11 --hardware mi355x --pdf tide-mi355x.pdf
```

Three pages:
1. Overview — headline number + regime bar chart
2. Per-model breakdown — log-scale bar chart with headline reference line
3. Per-model × regime heatmap — diagnostic detail, empty cells show where sweep
   didn't cover the regime

Requires `matplotlib` (the only optional dependency).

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
from tide import Cell, OperatingPoint, compute_tide

measurements = {
    Cell(model="llama70b", framework="vllm", precision="fp8",
         tensor_parallel=4, isl=1024, osl=1024): [
        OperatingPoint(concurrency=4, throughput_per_gpu=120.0, interactivity=18.5),
        OperatingPoint(concurrency=8, throughput_per_gpu=210.0, interactivity=15.2),
        # ...
    ],
    # ...
}

result = compute_tide(measurements)
print(f"TIDE = {result.headline:,.0f}")
print(f"Regime R1-R4: {[result.regime_scores.get(i) for i in range(4)]}")
```

`OperatingPoint.throughput_per_gpu` is in output tokens/sec/GPU.
`OperatingPoint.interactivity` is `1/TPOT`, i.e. output tokens/sec/user.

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
