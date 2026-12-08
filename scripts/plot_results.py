"""Generate summary statistics and diagnostic plots from results/*.csv."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def analyze_and_plot(results_dir: Path = Path("results")) -> Dict[str, float]:
    """Compute speedup, memory ratio, and step_ms slope; save plots."""
    decode_rows = load_csv(results_dir / "decode.csv")
    memory_rows = load_csv(results_dir / "memory.csv")
    cfg = json.loads((results_dir / "config_used.json").read_text(encoding="utf-8"))

    # Group decode rows by (arm, position) across repeats & overlapping prompt_lens,
    # and also by (arm, prompt_len) for per-context-bucket summaries.
    by_arm_pos: Dict[tuple[str, int], List[float]] = defaultdict(list)
    by_arm_plen: Dict[tuple[str, int], List[float]] = defaultdict(list)

    for r in decode_rows:
        arm = r["arm"]
        plen = int(r["prompt_len"])
        pos = int(r["position"])
        ms = float(r["step_ms"])
        by_arm_pos[(arm, pos)].append(ms)
        by_arm_plen[(arm, plen)].append(ms)

    # 1. Speedup of cache_gqa over no_cache at prompt_len=512
    gqa_512_med = float(np.median(by_arm_plen[("cache_gqa", 512)]))
    gqa_512_mean = float(np.mean(by_arm_plen[("cache_gqa", 512)]))
    nocache_512_med = float(np.median(by_arm_plen[("no_cache", 512)]))
    nocache_512_mean = float(np.mean(by_arm_plen[("no_cache", 512)]))
    speedup_512_med = nocache_512_med / gqa_512_med
    speedup_512_mean = nocache_512_mean / gqa_512_mean

    # 2. Byte ratio of cache_mha_equiv to cache_gqa
    gqa_bytes = {int(r["tokens"]): int(r["tensor_bytes"]) for r in memory_rows if r["arm"] == "cache_gqa"}
    mha_bytes = {int(r["tokens"]): int(r["tensor_bytes"]) for r in memory_rows if r["arm"] == "cache_mha_equiv"}
    byte_ratio = mha_bytes[2048] / gqa_bytes[2048]
    gqa_group_size = cfg["num_attention_heads"] / cfg["num_key_value_heads"]

    # 3. Slope of step_ms vs position for cache_gqa across the sweep (positions 32..2175)
    pos_points = sorted(
        (pos, float(np.median(vals)))
        for (arm, pos), vals in by_arm_pos.items()
        if arm == "cache_gqa"
    )
    xs = np.array([p[0] for p in pos_points], dtype=float)
    ys = np.array([p[1] for p in pos_points], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)

    baseline_pos32 = dict(pos_points)[32]
    threshold_20pct = baseline_pos32 * 1.20
    pos_20pct_empirical = next((int(pos) for pos, ms in pos_points if pos > 32 and ms >= threshold_20pct), None)
    pos_20pct_linear = (threshold_20pct - intercept) / slope if slope > 0 else None

    summary = {
        "gqa_512_median_ms": gqa_512_med,
        "nocache_512_median_ms": nocache_512_med,
        "speedup_512_median": speedup_512_med,
        "speedup_512_mean": speedup_512_mean,
        "byte_ratio_mha_to_gqa": byte_ratio,
        "gqa_group_size": gqa_group_size,
        "cache_gqa_slope_ms_per_token": float(slope),
        "cache_gqa_intercept_ms": float(intercept),
        "baseline_pos32_ms": float(baseline_pos32),
        "threshold_20pct_ms": float(threshold_20pct),
        "pos_20pct_empirical": float(pos_20pct_empirical) if pos_20pct_empirical is not None else -1.0,
        "pos_20pct_linear": float(pos_20pct_linear) if pos_20pct_linear is not None else -1.0,
    }
    print(json.dumps(summary, indent=2))

    # Plot 1: Decode step_ms vs position (cached arms vs no_cache)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for arm, color, label in [
        ("no_cache", "#d95f02", "no_cache (quadratic recompute)"),
        ("cache_gqa", "#1b9e77", "cache_gqa (3 KV heads)"),
        ("cache_mha_equiv", "#7570b3", "cache_mha_equiv (9 KV heads)"),
    ]:
        pts = sorted(
            (pos, float(np.median(vals)))
            for (a, pos), vals in by_arm_pos.items()
            if a == arm
        )
        px = [p[0] for p in pts]
        py = [p[1] for p in pts]
        axes[0].scatter(px, py, label=label, color=color, s=8, alpha=0.75)
        if arm != "no_cache":
            axes[1].scatter(px, py, label=label, color=color, s=10, alpha=0.65)

    axes[0].set_title("Decode Step Latency vs. Position (All Arms)")
    axes[0].set_xlabel("Context Position (tokens)")
    axes[0].set_ylabel("Decode Step Latency (ms)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(xs, slope * xs + intercept, "--", color="#111111", linewidth=1.2, label=f"cache_gqa fit ({slope*1000:.3f} ms/1k tok)")
    axes[1].axhline(threshold_20pct, linestyle=":", color="#e7298a", label=f"+20% over pos 32 ({threshold_20pct:.2f} ms)")
    axes[1].set_title("Cached Decode Latency Scaling (GQA vs MHA-equiv)")
    axes[1].set_xlabel("Context Position (tokens)")
    axes[1].set_ylabel("Decode Step Latency (ms)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(results_dir / "decode_latency_vs_position.png", dpi=150)
    plt.close(fig)

    # Plot 2: KV Cache Memory Scaling (Analytic vs Tensor vs RSS Delta)
    fig, ax = plt.subplots(figsize=(8, 5))
    for arm, color in [("cache_gqa", "#1b9e77"), ("cache_mha_equiv", "#7570b3")]:
        arm_rows = sorted((r for r in memory_rows if r["arm"] == arm), key=lambda x: int(x["tokens"]))
        toks = [int(r["tokens"]) for r in arm_rows]
        tensor_mb = [int(r["tensor_bytes"]) / (1024 ** 2) for r in arm_rows]
        rss_mb = [int(r["rss_delta_bytes"]) / (1024 ** 2) for r in arm_rows]
        ax.plot(toks, tensor_mb, "o-", color=color, label=f"{arm} tensor/analytic (MiB)")
        ax.plot(toks, rss_mb, "x--", color=color, alpha=0.8, label=f"{arm} RSS delta (MiB)")

    ax.set_title("KV Cache Memory Scaling: GQA (3 heads) vs MHA-equiv (9 heads)")
    ax.set_xlabel("Cached Sequence Length (tokens)")
    ax.set_ylabel("Memory Footprint (MiB)")
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(results_dir / "kv_memory_scaling.png", dpi=150)
    plt.close(fig)
    return summary


if __name__ == "__main__":
    analyze_and_plot()
