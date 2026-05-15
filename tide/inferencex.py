"""Load TIDE-ready measurements from an InferenceX-app DB dump.

InferenceX-app publishes weekly DB snapshots as zipped JSON to its GitHub
Releases (https://github.com/SemiAnalysisAI/InferenceX-app/releases). After
unzipping, the relevant files are `benchmark_results.json` and `configs.json`.

Schema (as of 2026-05):
  benchmark_results.json: list of {id, workflow_run_id, config_id, benchmark_type,
    date (ISO 8601), isl, osl, conc, metrics, error, ...}
    metrics: {output_tput_per_gpu, mean_intvty, mean_tpot, ...}
  configs.json: list of {id, model, framework, precision, hardware,
    decode_tp, prefill_tp, is_multinode, disagg, ...}
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .score import Cell, OperatingPoint


def load_inferencex_dump(
    dump_dir: Path | str,
    hardware: str,
    *,
    benchmark_type: str = "single_turn",
    include_multinode: bool = False,
    include_disagg: bool = False,
) -> dict[Cell, list[OperatingPoint]]:
    """Load measurements from an extracted InferenceX DB dump.

    Args:
      dump_dir: path to the extracted dump directory containing configs.json
        and benchmark_results.json.
      hardware: filter to this hardware tag (e.g. "mi355x", "b200", "h200").
      benchmark_type: which scenario class to load. The InferenceX schema has
        "single_turn" (fixed ISL/OSL) and "agentic_coding"; this tool only
        scores single_turn.
      include_multinode: if False (default), single-node configs only.
      include_disagg: if False (default), colocated prefill/decode only.

    Returns:
      Dict from cell identity to list of operating points. Already deduplicated:
      for any (cell, concurrency) pair appearing multiple times in the dump
      (e.g. across multiple workflow runs), the most recent measurement by
      `date` is kept.

    Raises:
      FileNotFoundError: if the required JSON files are missing.
      ValueError: if no measurements match the filters.
    """
    dump_dir = Path(dump_dir)
    configs_path = dump_dir / "configs.json"
    results_path = dump_dir / "benchmark_results.json"
    if not configs_path.exists():
        raise FileNotFoundError(f"configs.json not found in {dump_dir}")
    if not results_path.exists():
        raise FileNotFoundError(f"benchmark_results.json not found in {dump_dir}")

    configs_raw = json.loads(configs_path.read_text())
    configs = {c["id"]: c for c in configs_raw}

    rows = json.loads(results_path.read_text())

    # Per-row stored values: (date, decode_tput, decode_intvty, prefill_tput, prefill_intvty)
    latest: dict[tuple[Cell, int], tuple[str, float, float, float, float]] = {}
    for r in rows:
        if r.get("error"):
            continue
        if r["benchmark_type"] != benchmark_type:
            continue
        metrics = r.get("metrics")
        if not metrics:
            continue
        cfg = configs.get(r["config_id"])
        if not cfg or cfg["hardware"] != hardware:
            continue
        if not include_multinode and cfg["is_multinode"]:
            continue
        if not include_disagg and cfg["disagg"]:
            continue

        decode_tput = metrics.get("output_tput_per_gpu")
        decode_intvty = metrics.get("mean_intvty")
        prefill_tput = metrics.get("input_tput_per_gpu")
        ttft = metrics.get("mean_ttft")
        isl = r["isl"]

        if not decode_tput or not decode_intvty or decode_tput <= 0 or decode_intvty <= 0:
            continue
        # Prefill is optional — older rows or non-standard scenarios may lack
        # it. Encode "no prefill data" as zeros; the broken_floor will exclude
        # them from prefill scoring without affecting decode.
        if prefill_tput and prefill_tput > 0 and ttft and ttft > 0 and isl > 0:
            prefill_intvty = isl / ttft
            prefill_tput_val = float(prefill_tput)
        else:
            prefill_intvty = 0.0
            prefill_tput_val = 0.0

        cell = Cell(
            model=cfg["model"],
            framework=cfg["framework"],
            precision=cfg["precision"],
            tensor_parallel=cfg["decode_tp"],
            isl=isl,
            osl=r["osl"],
        )
        key = (cell, r["conc"])
        prev = latest.get(key)
        if prev is None or r["date"] > prev[0]:
            latest[key] = (r["date"], decode_tput, decode_intvty,
                           prefill_tput_val, prefill_intvty)

    if not latest:
        raise ValueError(
            f"No measurements matched hardware={hardware!r}, "
            f"benchmark_type={benchmark_type!r} in {dump_dir}"
        )

    measurements: dict[Cell, list[OperatingPoint]] = defaultdict(list)
    for (cell, conc), (_, d_tput, d_intvty, p_tput, p_intvty) in latest.items():
        measurements[cell].append(
            OperatingPoint(
                concurrency=conc,
                decode_throughput_per_gpu=d_tput,
                decode_interactivity=d_intvty,
                prefill_throughput_per_gpu=p_tput,
                prefill_interactivity=p_intvty,
            )
        )
    return dict(measurements)
