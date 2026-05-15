"""Sample hardware + model specs for AnalyticalRoofline.

WARNING: These numbers are approximate first-cut values intended as a
WORKED EXAMPLE, not authoritative specs. Verify and refine against vendor
data sheets and the actual model architecture before using in production.
In particular:

  - Peak FLOPS depend on quantization (FP4/FP8/FP16) and structured sparsity.
    Pick the rating matching the run you're scoring.
  - kv_bytes_per_token depends on GQA group count, head dimensions, and KV
    quantization. The numbers below assume FP8 KV cache.
  - weight_bytes_total assumes the listed quantization.

To roll your own table for non-listed models, build a ModelSpec from
the model's config.json and a HardwareSpec from the GPU's spec sheet.
"""

from __future__ import annotations

from .roofline import HardwareSpec, ModelSpec


# ---------- Hardware ----------

# AMD Instinct MI355X (CDNA 4) — approximate FP8 figures.
MI355X_FP8 = HardwareSpec(
    name="mi355x",
    hbm_bandwidth_bytes_per_sec=8.0e12,    # ~8 TB/s HBM3e
    peak_flops_per_sec=5.0e15,             # ~5 PFLOPS @ FP8
)
MI355X_FP4 = HardwareSpec(
    name="mi355x",
    hbm_bandwidth_bytes_per_sec=8.0e12,
    peak_flops_per_sec=10.0e15,            # ~10 PFLOPS @ FP4
)

# NVIDIA B200 — approximate
B200_FP8 = HardwareSpec(
    name="b200",
    hbm_bandwidth_bytes_per_sec=8.0e12,    # ~8 TB/s HBM3e
    peak_flops_per_sec=4.5e15,             # ~4.5 PFLOPS @ FP8 dense
)
B200_FP4 = HardwareSpec(
    name="b200",
    hbm_bandwidth_bytes_per_sec=8.0e12,
    peak_flops_per_sec=9.0e15,             # ~9 PFLOPS @ FP4 dense
)


# ---------- Models (rough estimates — refine from each model card) ----------

# LLaMA-3-70B at FP8
LLAMA70B_FP8 = ModelSpec(
    name="llama70b",
    weight_bytes_total=70e9,           # 70B params × 1 byte (FP8)
    flops_per_input_token=140e9,       # ~2 × params for dense forward pass
    # 80 layers × 8 GQA KV heads × 128 head_dim × 2 (K and V) × 1 byte (FP8) = 163_840 ≈ 160 KB/token
    kv_bytes_per_token=163_840,
)
LLAMA70B_FP4 = ModelSpec(
    name="llama70b",
    weight_bytes_total=35e9,
    flops_per_input_token=140e9,
    kv_bytes_per_token=163_840,        # KV typically kept at FP8 even with FP4 weights
)

# Qwen-3.5 — placeholder dense estimate
QWEN35_FP8 = ModelSpec(
    name="qwen3.5",
    weight_bytes_total=72e9,
    flops_per_input_token=144e9,
    kv_bytes_per_token=180_000,
)


# Convenience pre-built dicts for the worked example
MI355X_FP8_MODELS: dict[str, ModelSpec] = {
    "llama70b": LLAMA70B_FP8,
    "qwen3.5": QWEN35_FP8,
}

MI355X_FP4_MODELS: dict[str, ModelSpec] = {
    "llama70b": LLAMA70B_FP4,
}
