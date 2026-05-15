# TIDE — Design

**Throughput × Interactivity Density Envelope**

A single-number inference performance score for LLM serving, computed from a
full concurrency × TP × ISL/OSL × model sweep, with a regime-aware breakdown
that prevents the headline from hiding regressions in any one concurrency band.

## Motivation

The InferenceX dashboard plots `Throughput per GPU` against `Interactivity`
(both higher = better) and reports the Pareto frontier per `(model, ISL/OSL)`.
Two limitations for tracking performance changes on a fixed system:

1. **Best-point summarization hides regressions.** A change that improves the
   peak throughput point but degrades the rest of the envelope reads as a win.
2. **No single comparable number.** Pareto curves are visual; comparing
   two systems or two snapshots in time requires reducing to a scalar.

TIDE addresses both: every operating point contributes, and the result is one
scalar per system, plus a 4-element diagnostic vector that exposes which
concurrency regime moved.

## Two phases, reported separately

LLM inference has two performance phases with different bottlenecks:

- **Decode** — steady-state output token generation. The user-perceived rate
  is `1/TPOT`. Dominates user experience for long generations.
- **Prefill** — first-token / context processing. The user-perceived rate is
  `ISL/TTFT` (input tokens consumed per second). Dominates short prompts,
  RAG, and any workload where time-to-first-token matters.

TIDE reports two parallel headline numbers, one per phase. A change can move
one without moving the other; the two-number report makes that visible. We
deliberately do not combine them into a single scalar — the right weighting
is workload-specific (chat vs. RAG vs. agentic tools have different prefill
sensitivity) and we don't impose a default.

## Inputs

For each operating point `(model, framework, precision, TP, ISL/OSL, concurrency)`:

**Decode metrics:**
- `output_tput_per_gpu` — output tokens / sec / GPU (Y axis on InferenceX plots)
- `mean_intvty` — output tokens / sec / user, i.e. `1/TPOT` (X axis on InferenceX plots)

**Prefill metrics:**
- `input_tput_per_gpu` — input tokens / sec / GPU
- `mean_ttft` — seconds to first token. The TIDE loader converts this to
  `prefill_interactivity = ISL / TTFT`, giving input tokens per second per user.

All four map directly to the InferenceX `metrics` schema. Points missing
prefill data (older runs, certain scenarios) are excluded from prefill
scoring by the broken-config floor but still contribute to decode.

## Score formula

### Per-point score

```
S_decode(point)  = output_tput_per_gpu × (1 / TPOT)
S_prefill(point) = input_tput_per_gpu × (ISL / TTFT)
```

Both products have units of `tokens² / (sec² × GPU × user)`. Geometrically,
each is the area of the rectangle from origin to the operating point on the
relevant phase's Throughput-vs-Interactivity plot. Both axes are
"more is better," and the product penalizes operating points that win on one
axis only by collapsing on the other.

The absolute units don't matter for relative comparison — what matters is
that both factors increase together for a real improvement.

### Regime bins

Concurrency spans roughly two orders of magnitude (1 to 256+ on most sweeps)
and the regimes behave very differently — interactive workloads are
latency-bound, batch workloads are throughput-bound. A single geomean over
all concurrencies smooths over regime-specific changes.

Four disjoint log-uniform bins matching the power-of-2 sweep
(InferenceX default `step_size=2`):

| Regime | Range | Character |
|--------|-------|-----------|
| R1 | conc ∈ [1, 4]    | Interactive / latency-dominated |
| R2 | conc ∈ [5, 16]   | Light multi-user |
| R3 | conc ∈ [17, 64]  | Moderate batching |
| R4 | conc ∈ [65, 256] | Heavy batch / saturated throughput |

### Hierarchical geomean

The same hierarchy is applied independently for each phase:

```
S_regime(cell, r)  = geomean over concurrency points in regime r of S_phase(point)
S_cell(cell)       = geomean over POPULATED regimes (not all four required)
S_model(m)         = geomean over cells (framework, precision, TP, ISL/OSL) of S_cell
TIDE_phase         = geomean over models of S_model
```

Where a `cell` is the tuple `(model, framework, precision, TP, ISL/OSL)` —
one identity that gets swept across concurrency.

Each level uses geomean to:

- Weight relative improvements equally (a 2× win on model A and a 50% loss on
  model B cancel)
- Resist outliers (one cell improving 10× doesn't dominate)
- Match the standard SPEC / composite benchmark convention

### Why geomean over *populated* regimes per cell

Real InferenceX sweeps do not uniformly cover R1–R4. Coverage on a recent
mi355x snapshot:

| Bins covered     | % of cells |
|------------------|------------|
| R1+R2+R3+R4      | 37%        |
| R1+R2+R3 only    | 46%        |
| Other partial    | 17%        |

Requiring all four would exclude most data. Geomeaning over what's populated
gives each cell one score; the per-cell scores are then equal-weighted across
the model. As long as both runs being compared use the same sweep matrix
(same regimes populated per cell), the comparison is valid.

### Broken-config floor

Operating points where `output_tput_per_gpu × mean_intvty < 5.0` are excluded
as broken/WIP. Empirically, working configs produce products of 50–10,000+
on real GPUs; values < 5 indicate a hung backend or misconfigured run. The
threshold is configurable.

## Reporting

For each phase (decode and prefill), three artifacts are co-published:

1. **TIDE Score** — single scalar headline
2. **Regime vector** — `(R1, R2, R3, R4)` geomeans (across all models)
3. **Per-model vector** — one score per model, plus its R1–R4 breakdown

Plus coverage metadata: cells used, models present, regimes populated. Decode
and prefill share the same coverage (same operating points) but apply the
broken-config floor independently, so the cell count can differ slightly.

## Roofline normalization (optional)

When a per-operating-point roofline is available, TIDE can be reported as a
utilization fraction in (0, 1] — "geomean utilization across the swept
envelope" — instead of a raw product. Mechanically:

```
U(point)          = S_phase(point) / S_roofline_phase(point)     in (0, 1]
TIDE_pct          = same hierarchical geomean, but over U(point)
```

The aggregation is unchanged; only the per-point value is normalized.

### Why bother

- **Cross-hardware comparison becomes meaningful.** Comparing mi355x TIDE
  to b200 TIDE numerically is contaminated by silicon differences in the
  raw form; expressed as utilization both numbers describe "how much of
  the silicon's potential is being used," which is the question that
  matters when picking architecture for a workload.
- **Absolute headroom is visible.** "42% utilization, 58% room to grow"
  is more actionable than "score 7,327."
- **Same-system trend tracking is unchanged.** For fixed rooflines,
  `TIDE_pct_new / TIDE_pct_old = TIDE_raw_new / TIDE_raw_old`, so
  cross-snapshot ratios are identical to the raw-product flow.

### Decode roofline (HBM-bound)

```
time_per_step      = (W + C × KV_per_token × avg_position) / (TP × HBM_per_gpu)
intvty_max         = 1 / time_per_step
tput_per_gpu_max   = C / (TP × time_per_step)
decode_roofline    = tput_per_gpu_max × intvty_max
```

Where `W` is total model weight bytes, `KV_per_token` is KV cache bytes per
token, and `avg_position = ISL + OSL/2` (midpoint of generation). The
product is non-monotonic in C: it grows linearly with C while weights
dominate the HBM traffic, then shrinks as 1/C once KV reads dominate. The
crossover is around `C ≈ W / (KV_per_token × avg_position)`.

### Prefill roofline (FLOP-bound, fair-share)

```
tput_per_gpu_max   = peak_FLOPS_per_gpu / FLOPs_per_token
intvty_max(C)      = TP × peak_FLOPS_per_gpu / (C × FLOPs_per_token)
prefill_roofline   = tput_per_gpu_max × intvty_max(C)
```

The prefill intvty bound is the fair-share form — what's achievable when
prefill compute is split across C concurrent requests. The single-isolated-
request bound is higher by a factor of C but unreachable except at C=1, so
fair-share is the meaningful ceiling.

Both rooflines ignore tensor-parallel communication overhead and (for
prefill) attention's O(ISL²) cost. They are conservative upper bounds —
real implementations always sit below.

### Two ways to supply rooflines

**`AnalyticalRoofline(hardware, models)`** computes the formulas above from
`HardwareSpec` (per-GPU HBM bandwidth, peak FLOPS) and `ModelSpec` (weight
bytes, FLOPs/token, KV bytes/token). Sample tables for MI355X and B200 are
in `tide/roofline_specs.py` with the caveat that the numbers are
approximations meant for the worked example, not authoritative specs.

**`EmpiricalBestRoofline(measurements)`** uses the best-observed product
per `(cell, phase)` across the swept concurrencies. Free, but the ceiling
moves with each snapshot, so it's only meaningful for within-snapshot
analysis. For trend tracking, compute the empirical roofline once from a
reference snapshot and reuse it.

Both implement the same `Roofline` protocol —
`(Cell, concurrency, Phase) → roofline_product | None`. Users supplying
their own analysis (e.g., from a hardware vendor's official spec sheet)
just write a callable.

## Cross-snapshot improvement tracking

Naively comparing `TIDE_new / TIDE_old` conflates real performance change
with sweep matrix changes (configs added/removed, concurrency range extended,
new models). To track actual improvement:

1. Intersect coverage on `(model, framework, precision, TP, ISL/OSL, conc)`
   — only operating points present in *both* runs count.
2. Compute TIDE on the intersected set for both runs.
3. Report `TIDE_new / TIDE_old` as the improvement ratio.
4. Separately report coverage delta: cells added, cells removed, cells regressed
   to non-functional (in old but failing in new).

The headline ratio answers "did the same configs get faster?" The coverage
delta answers "what changed about what we measure?" Both matter; conflating
them gives misleading numbers.

## Empirical validation

Pressure-tested against InferenceX-app DB dumps for 2026-03-30 and
2026-05-11 (6-week interval), 4 hardware platforms, 9 models. Findings:

- Methodology runs cleanly on real data without modification beyond the
  populated-bin handling.
- Regime breakdown exposed a 73% R4 regression on mi355x that the headline
  number masked (headline 0.93×, R4 alone 0.27×).
- Coverage shifts contaminate cross-snapshot comparisons unless intersected
  (e.g., qwen3.5 on mi355x reads as 4.3× without intersection, mostly from
  new sweep cells rather than per-config improvement).
- Surfaced broken configs (dsv4 atom/vllm-fp8 produced near-zero throughputs)
  that motivated the broken-config floor.
- Two-phase reporting surfaced phase-specific tradeoffs invisible in
  decode-only: on the same intersected mi355x coverage, qwen3.5 decode
  improved 2.07× while its prefill regressed 0.85× — a workload-specific
  tradeoff (likely larger decode batches at the cost of prefill latency)
  that would be hidden by any combined-headline scheme.

## Alternatives Considered

### Pareto-frontier area integration

For each `(model, ISL/OSL)` cell, compute the area under the Pareto frontier
on the Throughput-vs-Interactivity plot, then geomean across cells.

**Rejected because:** Only the envelope-defining points contribute. By
construction this is what InferenceX already publishes ("best-point-per-cell"
geomean was 3.2× the TIDE score on the mi355x data — because it ignores
non-envelope points). For tracking *all* concurrency/TP behavior on a fixed
system, every point should count.

### Flat geomean over all operating points

```
TIDE_flat = geomean over all (model, cell, conc) of (T/G × intvty)
```

**Rejected because:**

- Models with more swept configs dominate (gptoss120b had 15 cells, dsv4 had
  4 — flat geomean would weight them unequally).
- Concurrency regimes with more sample points dominate (most sweeps have more
  points in conc 4–16 than 64–256, biasing the score toward interactive perf).
- Empirically gave a number 2.5× higher than the hierarchical version with
  no clear interpretation.

### Separate throughput and interactivity geomeans

Report two numbers per phase: `geomean(T/G)` and `geomean(intvty)`.

**Rejected because:** Loses the single-number-per-phase property the design
requires. Useful as a diagnostic alongside the headline (and is, in the
per-regime breakdown), but not as the headline.

### Single combined headline mixing decode and prefill

Some weighted combination like `TIDE = TIDE_decode^α × TIDE_prefill^β` to
get one scalar.

**Rejected because:** The right weighting is workload-specific. Chat with
short prompts is prefill-dominated; long-context summarization is
decode-dominated; agentic tool calls split roughly evenly. Any default
choice biases the headline against one regime of workloads. Two separate
numbers is the honest answer; consumers who want a combined view should
weight the phases explicitly with their workload mix in mind.

### Weighted geomean with α ≠ β

```
S(point) = T/G^α × intvty^β    (α + β = 2)
```

**Rejected as default because:** No principled way to pick the weights
without a stated workload SLO. Equal-weighted (α=β=1) treats Pareto-frontier
moves as neutral, which is the right default. Workload-specific weights are
left as a future extension if users have an SLO bias.

### Arithmetic mean instead of geomean

**Rejected because:** Not invariant to scaling, and a single high-throughput
data point dominates. Standard objection — same reason SPEC, PARSEC, and
similar composite benchmarks all use geomean.

### Linear concurrency bins (1–64, 65–128, 129–256, …)

**Rejected because:** Concurrency has multiplicative effects. Most of the
interesting Pareto dynamics happen below conc=32; linear bins would put 87%
of meaningful operating points in the first bin.

### Requiring R1–R4 full coverage as a hard constraint

**Rejected because:** Coverage data shows 30–97% of cells (depending on
hardware) lack R4. Requiring full coverage would discard most data. Per-cell
adaptive bin handling is the practical alternative.

## Non-goals

- **Cross-hardware absolute comparison without rooflines.** Raw TIDE
  numbers compare snapshots on the same system; raw mi355x vs b200 is
  contaminated by silicon differences. With roofline normalization,
  cross-hardware utilization fractions ARE meaningful.
- **Tracking power, cost, or perf/W.** Out of scope. The InferenceX dataset
  contains the inputs; a follow-on metric could combine TIDE with power
  telemetry.
- **Replacing the InferenceX dashboard.** TIDE is a complementary scalar for
  trend tracking; the dashboard's curves remain the primary diagnostic.
