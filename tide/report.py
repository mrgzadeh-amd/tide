"""PDF report renderer for a TideResult.

Three pages:
  1. Overview — headline number + regime bar chart
  2. Per-model breakdown — horizontal bar chart, log scale
  3. Per-model x regime heatmap — diagnostic detail
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from .score import REGIMES, TideResult


_REGIME_TITLES = ["R1\nInteractive", "R2\nLight multi", "R3\nMod batch", "R4\nHeavy batch"]
_REGIME_RANGES = [f"conc {lo}-{hi}" for lo, hi in REGIMES]
_BAR_COLOR = "#3a6ea5"
_ACCENT = "#1a3a5c"


def render_pdf(
    result: TideResult,
    output: Path | str,
    *,
    hardware: str,
    snapshot_label: str = "",
) -> None:
    """Render a 3-page TIDE report to PDF.

    Args:
      result: scored output from compute_tide().
      output: destination .pdf path.
      hardware: hardware tag for the header (e.g. "MI355X").
      snapshot_label: optional caption shown under the hardware (e.g. a date).
    """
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

    with PdfPages(output) as pdf:
        _render_overview(pdf, result, hardware, snapshot_label)
        _render_per_model(pdf, result, hardware)
        _render_heatmap(pdf, result, hardware)

        info = pdf.infodict()
        info["Title"] = f"TIDE Report — {hardware}"
        info["Subject"] = "LLM inference performance score"
        info["Creator"] = "TIDE benchmark"


def _header(fig, hardware: str, snapshot_label: str) -> None:
    fig.text(0.06, 0.955, "TIDE", fontsize=18, weight="bold", color=_ACCENT)
    fig.text(0.06, 0.935, "Throughput × Interactivity Density Envelope",
             fontsize=9, color="#666666")
    fig.text(0.94, 0.955, hardware.upper(), fontsize=14, weight="bold",
             ha="right", color=_ACCENT)
    if snapshot_label:
        fig.text(0.94, 0.935, snapshot_label, fontsize=9, ha="right", color="#666666")
    # Underline
    fig.add_artist(plt.Line2D([0.06, 0.94], [0.918, 0.918], color="#cccccc", linewidth=0.5))


def _footer(fig, page: int, total: int) -> None:
    fig.text(0.94, 0.03, f"Page {page} of {total}", fontsize=8,
             ha="right", color="#999999")
    fig.text(0.06, 0.03, "tide benchmark · apache-2.0",
             fontsize=8, color="#999999")


def _render_overview(pdf: PdfPages, result: TideResult, hardware: str, snapshot: str) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    _header(fig, hardware, snapshot)

    # Headline number, dominant element
    fig.text(0.5, 0.72, f"{result.headline:,.0f}",
             fontsize=88, weight="bold", ha="center", color=_ACCENT)
    fig.text(0.5, 0.655, "TIDE Score", fontsize=14, ha="center", color="#666666")

    # Coverage line
    n_models = len(result.per_model_scores)
    coverage_parts = [
        f"{result.cells_used} cells",
        f"{n_models} models",
    ]
    if result.cells_excluded:
        coverage_parts.append(f"{result.cells_excluded} excluded < floor {result.broken_floor:g}")
    fig.text(0.5, 0.61, "  ·  ".join(coverage_parts),
             fontsize=11, ha="center", color="#666666")

    # Regime bar chart
    ax = fig.add_axes([0.12, 0.13, 0.76, 0.38])
    values = [result.regime_scores.get(i, np.nan) for i in range(4)]
    has_data = [v == v for v in values]  # NaN check via self-comparison
    x = np.arange(4)
    bars = ax.bar(
        x,
        [v if h else 0 for v, h in zip(values, has_data)],
        color=[_BAR_COLOR if h else "#dddddd" for h in has_data],
        edgecolor="none",
        width=0.65,
    )
    ax.set_xticks(x)
    full_labels = [f"{t}\n{r}" for t, r in zip(_REGIME_TITLES, _REGIME_RANGES)]
    ax.set_xticklabels(full_labels, fontsize=9)
    ax.set_ylabel("Score (geomean across models)", fontsize=10)
    ax.set_title("Regime breakdown", loc="left", fontsize=12, color=_ACCENT, pad=12)
    ax.grid(axis="y", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)

    # Annotate each bar
    for bar, val, h in zip(bars, values, has_data):
        if not h:
            ax.text(bar.get_x() + bar.get_width() / 2, 0.02 * max(v for v in values if v == v),
                    "no data", ha="center", fontsize=9, color="#999999")
            continue
        ax.annotate(
            f"{val:,.0f}",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            fontsize=10,
            color="#333333",
        )

    _footer(fig, 1, 3)
    pdf.savefig(fig)
    plt.close(fig)


def _render_per_model(pdf: PdfPages, result: TideResult, hardware: str) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    _header(fig, hardware, "")

    fig.text(0.06, 0.88, "Per-model breakdown",
             fontsize=14, weight="bold", color=_ACCENT)
    fig.text(0.06, 0.86, "Cell-geomean score per model. Log scale (models span orders of magnitude).",
             fontsize=9, color="#666666")

    models_sorted = sorted(result.per_model_scores.items(), key=lambda kv: kv[1])
    names = [m for m, _ in models_sorted]
    scores = [s for _, s in models_sorted]

    # Cell counts per model
    cell_counts = {
        m: sum(1 for c, r in result.per_model_regime_scores.get(m, {}).items())
        for m in names
    }

    ax = fig.add_axes([0.22, 0.12, 0.66, 0.72])
    y = np.arange(len(names))
    bars = ax.barh(y, scores, color=_BAR_COLOR, edgecolor="none", height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel("Score (log scale)", fontsize=10)
    ax.grid(axis="x", which="both", alpha=0.3, linestyle="--", linewidth=0.5)
    ax.set_axisbelow(True)

    # Headline reference line
    ax.axvline(result.headline, color=_ACCENT, linestyle=":", linewidth=1, alpha=0.7)
    ax.text(result.headline, len(names) - 0.3, f" headline\n  {result.headline:,.0f}",
            fontsize=8, color=_ACCENT, va="bottom")

    # Annotate each bar with the score and regime count
    for bar, val, name in zip(bars, scores, names):
        regime_count = len(result.per_model_regime_scores.get(name, {}))
        regime_str = f"R{regime_count}" if regime_count else "—"
        ax.text(val, bar.get_y() + bar.get_height() / 2,
                f"  {val:,.0f}",
                fontsize=9, va="center", color="#333333")

    _footer(fig, 2, 3)
    pdf.savefig(fig)
    plt.close(fig)


def _render_heatmap(pdf: PdfPages, result: TideResult, hardware: str) -> None:
    fig = plt.figure(figsize=(8.5, 11))
    _header(fig, hardware, "")

    fig.text(0.06, 0.88, "Per-model × Regime detail",
             fontsize=14, weight="bold", color=_ACCENT)
    fig.text(0.06, 0.86,
             "Score at each (model, regime) cell. Empty cells = sweep didn't cover that regime.",
             fontsize=9, color="#666666")

    # Build matrix: rows = models (sorted by overall score desc), cols = R1..R4
    models_sorted = sorted(
        result.per_model_scores.items(), key=lambda kv: -kv[1]
    )
    n_models = len(models_sorted)
    n_regimes = len(REGIMES)
    matrix = np.full((n_models, n_regimes), np.nan)
    for i, (m, _) in enumerate(models_sorted):
        regimes = result.per_model_regime_scores.get(m, {})
        for r, v in regimes.items():
            matrix[i, r] = v

    ax = fig.add_axes([0.22, 0.12, 0.66, 0.72])

    # Log color scale (clip to positive)
    with np.errstate(invalid="ignore"):
        log_matrix = np.log10(np.where(matrix > 0, matrix, np.nan))
    vmin = np.nanmin(log_matrix) if np.any(np.isfinite(log_matrix)) else 0
    vmax = np.nanmax(log_matrix) if np.any(np.isfinite(log_matrix)) else 1
    im = ax.imshow(log_matrix, aspect="auto", cmap="viridis",
                   vmin=vmin, vmax=vmax)

    ax.set_xticks(range(n_regimes))
    ax.set_xticklabels([f"R{i+1}\n{_REGIME_RANGES[i]}" for i in range(n_regimes)],
                       fontsize=9)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels([m for m, _ in models_sorted], fontsize=10)
    ax.set_xlabel("Concurrency regime", fontsize=10)

    # Cell annotations
    for i in range(n_models):
        for j in range(n_regimes):
            v = matrix[i, j]
            if v == v:  # not NaN
                # Pick text color based on log value relative to range
                lv = np.log10(v)
                normalized = (lv - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                text_color = "white" if normalized < 0.5 else "black"
                ax.text(j, i, f"{v:,.0f}", ha="center", va="center",
                        fontsize=9, color=text_color)
            else:
                ax.text(j, i, "—", ha="center", va="center",
                        fontsize=11, color="#999999")

    # Colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label("log₁₀(score)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    _footer(fig, 3, 3)
    pdf.savefig(fig)
    plt.close(fig)
