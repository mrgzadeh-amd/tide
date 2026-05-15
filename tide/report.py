"""PDF report renderer for TIDE results.

For each phase (decode and/or prefill) the report has three pages:
  1. Overview — headline number + regime bar chart
  2. Per-model breakdown — horizontal bar chart, log scale
  3. Per-model x regime heatmap — diagnostic detail

If both phases are passed, the report is 6 pages with phase labels in each
page header.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .score import REGIMES, Phase, TideResult


_REGIME_TITLES = ["R1\nInteractive", "R2\nLight multi", "R3\nMod batch", "R4\nHeavy batch"]
_REGIME_RANGES = [f"conc {lo}-{hi}" for lo, hi in REGIMES]
_BAR_COLOR_DECODE = "#3a6ea5"
_BAR_COLOR_PREFILL = "#a55a3a"
_ACCENT = "#1a3a5c"


def _bar_color(phase: Phase) -> str:
    return _BAR_COLOR_PREFILL if phase is Phase.PREFILL else _BAR_COLOR_DECODE


def _cmap_for_phase(phase: Phase) -> str:
    # viridis for decode, plasma for prefill — visually distinct
    return "plasma" if phase is Phase.PREFILL else "viridis"


def _fmt(value: float, normalized: bool) -> str:
    if normalized:
        return f"{value * 100:.1f}%"
    return f"{value:,.0f}"


def render_pdf(
    decode_result: TideResult | None,
    prefill_result: TideResult | None,
    output: Path | str,
    *,
    hardware: str,
    snapshot_label: str = "",
) -> None:
    """Render a TIDE report. Pass one or both phase results.

    Args:
      decode_result: scored output for Phase.DECODE, or None to skip.
      prefill_result: scored output for Phase.PREFILL, or None to skip.
      output: destination .pdf path.
      hardware: hardware tag for the header (e.g. "MI355X").
      snapshot_label: optional caption shown under the hardware (e.g. a date).
    """
    if decode_result is None and prefill_result is None:
        raise ValueError("At least one of decode_result or prefill_result must be provided")

    output = Path(output)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "axes.labelcolor": "#333333",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
    })

    # Pages per phase + total page count for footers
    phase_results = [r for r in (decode_result, prefill_result) if r is not None]
    total_pages = 3 * len(phase_results)

    with PdfPages(output) as pdf:
        page_no = 0
        for result in phase_results:
            page_no += 1
            _render_overview(pdf, result, hardware, snapshot_label, page_no, total_pages)
            page_no += 1
            _render_per_model(pdf, result, hardware, page_no, total_pages)
            page_no += 1
            _render_heatmap(pdf, result, hardware, page_no, total_pages)

        info = pdf.infodict()
        phases = " + ".join(r.phase.value for r in phase_results)
        info["Title"] = f"TIDE Report — {hardware} ({phases})"
        info["Subject"] = "LLM inference performance score"
        info["Creator"] = "TIDE benchmark"


def _header(fig, phase: Phase, hardware: str, snapshot_label: str) -> None:
    fig.text(0.06, 0.955, "TIDE", fontsize=18, weight="bold", color=_ACCENT)
    phase_text = "Decode" if phase is Phase.DECODE else "Prefill"
    fig.text(0.06, 0.935, f"{phase_text}  ·  Throughput × Interactivity Density Envelope",
             fontsize=9, color="#666666")
    fig.text(0.94, 0.955, hardware.upper(), fontsize=14, weight="bold",
             ha="right", color=_ACCENT)
    if snapshot_label:
        fig.text(0.94, 0.935, snapshot_label, fontsize=9, ha="right", color="#666666")
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.918, 0.918], color="#cccccc", linewidth=0.5))


def _footer(fig, page: int, total: int) -> None:
    fig.text(0.94, 0.03, f"Page {page} of {total}", fontsize=8,
             ha="right", color="#999999")
    fig.text(0.06, 0.03, "tide benchmark · apache-2.0",
             fontsize=8, color="#999999")


def _render_overview(pdf: PdfPages, result: TideResult, hardware: str, snapshot: str,
                     page: int, total: int) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    _header(fig, result.phase, hardware, snapshot)

    # Headline number, dominant element
    headline_text = _fmt(result.headline, result.normalized)
    fig.text(0.5, 0.72, headline_text,
             fontsize=88, weight="bold", ha="center", color=_ACCENT)
    phase_text = "Decode" if result.phase is Phase.DECODE else "Prefill"
    score_caption = f"TIDE {phase_text} Score"
    if result.normalized:
        score_caption += "  (% of roofline)"
    fig.text(0.5, 0.655, score_caption,
             fontsize=14, ha="center", color="#666666")

    n_models = len(result.per_model_scores)
    coverage_parts = [
        f"{result.cells_used} cells",
        f"{n_models} models",
    ]
    if result.cells_excluded:
        coverage_parts.append(f"{result.cells_excluded} excluded < floor {result.broken_floor:g}")
    if result.cells_missing_roofline:
        coverage_parts.append(f"{result.cells_missing_roofline} no roofline")
    fig.text(0.5, 0.61, "  ·  ".join(coverage_parts),
             fontsize=11, ha="center", color="#666666")

    # Regime bar chart
    ax = fig.add_axes([0.12, 0.13, 0.76, 0.38])
    values = [result.regime_scores.get(i, np.nan) for i in range(4)]
    has_data = [v == v for v in values]
    x = np.arange(4)
    bar_color = _bar_color(result.phase)
    bars = ax.bar(
        x,
        [v if h else 0 for v, h in zip(values, has_data)],
        color=[bar_color if h else "#dddddd" for h in has_data],
        edgecolor="none",
        width=0.65,
    )
    ax.set_xticks(x)
    full_labels = [f"{t}\n{r}" for t, r in zip(_REGIME_TITLES, _REGIME_RANGES)]
    ax.set_xticklabels(full_labels, fontsize=9)
    ylabel = "Utilization" if result.normalized else "Score (geomean across models)"
    ax.set_ylabel(ylabel, fontsize=10)
    if result.normalized:
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_title("Regime breakdown", loc="left", fontsize=12, color=_ACCENT, pad=12)
    ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)

    for bar, val, h in zip(bars, values, has_data):
        if not h:
            populated = [v for v in values if v == v]
            ax.text(bar.get_x() + bar.get_width() / 2,
                    0.02 * (max(populated) if populated else 1),
                    "no data", ha="center", fontsize=9, color="#999999")
            continue
        ax.annotate(
            _fmt(val, result.normalized),
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            color="#333333",
        )

    _footer(fig, page, total)
    pdf.savefig(fig)
    plt.close(fig)


def _render_per_model(pdf: PdfPages, result: TideResult, hardware: str,
                      page: int, total: int) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    _header(fig, result.phase, hardware, "")

    phase_text = "Decode" if result.phase is Phase.DECODE else "Prefill"
    fig.text(0.06, 0.88, f"Per-model breakdown — {phase_text}",
             fontsize=14, weight="bold", color=_ACCENT)
    fig.text(0.06, 0.86, "Cell-geomean score per model. Log scale (models span orders of magnitude).",
             fontsize=9, color="#666666")

    models_sorted = sorted(result.per_model_scores.items(), key=lambda kv: kv[1])
    names = [m for m, _ in models_sorted]
    scores = [s for _, s in models_sorted]

    ax = fig.add_axes([0.22, 0.12, 0.66, 0.72])
    y = np.arange(len(names))
    bar_color = _bar_color(result.phase)
    bars = ax.barh(y, scores, color=bar_color, edgecolor="none", height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    if result.normalized:
        ax.set_xlim(0, max(max(scores), result.headline) * 1.15)
        from matplotlib.ticker import FuncFormatter
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
        ax.set_xlabel("Utilization", fontsize=10)
    else:
        ax.set_xscale("log")
        ax.set_xlabel("Score (log scale)", fontsize=10)
    ax.grid(axis="x", which="both", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)

    ax.axvline(result.headline, color=_ACCENT, linestyle=":", linewidth=1, alpha=0.7)
    ax.text(result.headline, len(names) - 0.3,
            f" headline\n  {_fmt(result.headline, result.normalized)}",
            fontsize=8, color=_ACCENT, va="bottom")

    for bar, val in zip(bars, scores):
        ax.text(val, bar.get_y() + bar.get_height() / 2,
                f"  {_fmt(val, result.normalized)}",
                fontsize=9, va="center", color="#333333")

    _footer(fig, page, total)
    pdf.savefig(fig)
    plt.close(fig)


def _render_heatmap(pdf: PdfPages, result: TideResult, hardware: str,
                    page: int, total: int) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    _header(fig, result.phase, hardware, "")

    phase_text = "Decode" if result.phase is Phase.DECODE else "Prefill"
    fig.text(0.06, 0.88, f"Per-model × Regime detail — {phase_text}",
             fontsize=14, weight="bold", color=_ACCENT)
    fig.text(0.06, 0.86,
             "Score at each (model, regime) cell. Empty cells = sweep didn't cover that regime.",
             fontsize=9, color="#666666")

    models_sorted = sorted(result.per_model_scores.items(), key=lambda kv: -kv[1])
    n_models = len(models_sorted)
    n_regimes = len(REGIMES)
    matrix = np.full((n_models, n_regimes), np.nan)
    for i, (m, _) in enumerate(models_sorted):
        regimes = result.per_model_regime_scores.get(m, {})
        for r, v in regimes.items():
            matrix[i, r] = v

    ax = fig.add_axes([0.22, 0.12, 0.66, 0.72])
    cmap = _cmap_for_phase(result.phase)
    if result.normalized:
        # Linear scale on the raw fraction in (0, 1].
        plot_matrix = matrix
        vmin = 0.0
        vmax = float(np.nanmax(plot_matrix)) if np.any(np.isfinite(plot_matrix)) else 1.0
        if vmax <= 0:
            vmax = 1.0
        cbar_label = "Utilization"
    else:
        with np.errstate(invalid="ignore"):
            plot_matrix = np.log10(np.where(matrix > 0, matrix, np.nan))
        vmin = np.nanmin(plot_matrix) if np.any(np.isfinite(plot_matrix)) else 0
        vmax = np.nanmax(plot_matrix) if np.any(np.isfinite(plot_matrix)) else 1
        cbar_label = "log₁₀(score)"
    im = ax.imshow(plot_matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(range(n_regimes))
    ax.set_xticklabels([f"R{i+1}\n{_REGIME_RANGES[i]}" for i in range(n_regimes)],
                       fontsize=9)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels([m for m, _ in models_sorted], fontsize=10)
    ax.set_xlabel("Concurrency regime", fontsize=10)

    for i in range(n_models):
        for j in range(n_regimes):
            v = matrix[i, j]
            if v == v:
                cell_norm_pos = plot_matrix[i, j]
                normalized_pos = ((cell_norm_pos - vmin) / (vmax - vmin)
                                  if vmax > vmin else 0.5)
                text_color = "white" if normalized_pos < 0.5 else "black"
                ax.text(j, i, _fmt(v, result.normalized),
                        ha="center", va="center",
                        fontsize=9, color=text_color)
            else:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=11, color="#999999")

    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    if result.normalized:
        from matplotlib.ticker import FuncFormatter
        cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    cbar.set_label(cbar_label, fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    _footer(fig, page, total)
    pdf.savefig(fig)
    plt.close(fig)
