# SmolLM2-135M KV Cache Inference Engine — Quantitative Analysis

**Hardware & Runtime:** `13th Gen Intel(R) Core(TM) i5-13450HX` (10 physical cores: 6 P-cores + 4 E-cores, 16 logical processors), 16 GiB DDR5-5600 RAM, Windows x86_64, PyTorch 2.15.0 (`float32`), locked to `torch.set_num_threads(6)` (verified at `592.7%` CPU across 6 active worker threads in [htop_screenshot.png](htop_screenshot.png) and [machine.txt](machine.txt)).

---

## 1. Model Configuration & Correctness Parity

Extracted dynamically from HuggingFace `config.json` into [config_used.json](config_used.json):
- `num_hidden_layers`: `30`
- `num_attention_heads`: `9`
- `num_key_value_heads`: `3`
- `head_dim`: `64`
- Derived GQA group size: `num_attention_heads / num_key_value_heads = 9 / 3 = 3`

Across all 5 fixed prompts in [../inputs/prompts.json](../inputs/prompts.json) and 20 greedy steps each (100 total rows in [parity.csv](parity.csv)), `CustomSmolLM2Decoder` achieved:
- **Maximum absolute logit difference (`max_abs_diff`)**: `4.387e-05` (strictly `< 1e-3`).
- **Greedy token parity (`argmax_match`)**: `100 / 100` (`100%`).

When an off-by-one cache-write bug (`token t -> slot t - 1`) was temporarily injected, parity passed prefill at step 1 (`max_abs_diff <= 2.86e-05`) and **diverged at step 2** (`max_abs_diff` spiked to `3.95–17.51` with `argmax_match=0` on prompts 1, 2, 4, and 5), as documented in [induced_bug.log](induced_bug.log).

---

## 2. Latency Speedup of `cache_gqa` over `no_cache` at Prompt Length 512

From [decode.csv](decode.csv) (3 repeats × 128 generated tokens = 384 steps per arm and prompt length, `threads=6`):

| Prompt Length | `no_cache` Median (ms) | `no_cache` Mean (ms) | `cache_gqa` Median (ms) | `cache_gqa` Mean (ms) | `cache_mha_equiv` Median (ms) | Speedup (`no_cache / cache_gqa`) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 97.69 | 98.70 | 27.37 | 28.20 | 27.60 | **3.57x** |
| 128 | 165.37 | 168.87 | 29.25 | 30.53 | 28.19 | **5.65x** |
| **512** | **462.79** | **461.09** | **36.20** | **36.35** | **31.53** | **12.78x** (mean: **12.68x**) |
| 1024 | 968.51 | 968.50 | 33.89 | 34.81 | 34.42 | **28.58x** |
| 2048 | 2261.61 | 2283.17 | 47.51 | 48.91 | 38.68 | **47.60x** |

- **Answer (Prompt Length 512 Speedup):** At `prompt_len=512`, `cache_gqa` achieves a **12.78x** median latency speedup (`462.79 ms` down to `36.20 ms`) and **12.68x** mean latency speedup (`461.09 ms` down to `36.35 ms`) over `no_cache`.
- **Superlinear `no_cache` scaling:** In `no_cache`, moving from `prompt_len=1024` (average sequence length `1088`) to `prompt_len=2048` (average sequence length `2112`, a `1.94x` token increase) causes median step latency to jump `2.34x` (`968.51 ms -> 2261.61 ms`), confirming superlinear per-step growth and $O(T^2)$ cumulative generation cost as full-sequence projections and attention matrices are recomputed on every step. By `prompt_len=2048`, `cache_gqa` is **47.60x** faster per step.

![Decode Step Latency vs Position](decode_latency_vs_position.png)

---

## 3. KV Cache Memory Footprint & Byte Ratio (`cache_mha_equiv` vs `cache_gqa`)

From [memory.csv](memory.csv) (`float32`, `bytes_per_elem = 4`), using the analytic formula:
$$\text{Analytic Bytes} = 2 \times 4 \times 30 \times \text{kv\_heads} \times 64 \times \text{tokens}$$

| Arm | Tokens | `analytic_bytes` | `tensor_bytes` | `rss_delta_bytes` | RSS Overhead vs Tensor |
|---|---:|---:|---:|---:|---:|
| `cache_gqa` (3 heads) | 32 | 1,474,560 | 1,474,560 | 1,515,520 | +2.78% |
| `cache_gqa` (3 heads) | 128 | 5,898,240 | 5,898,240 | 5,910,528 | +0.21% |
| `cache_gqa` (3 heads) | 512 | 23,592,960 | 23,592,960 | 23,629,824 | +0.16% |
| `cache_gqa` (3 heads) | 1024 | 47,185,920 | 47,185,920 | 47,222,784 | +0.08% |
| `cache_gqa` (3 heads) | 2048 | 94,371,840 | 94,371,840 | 94,408,704 | +0.04% |
| `cache_mha_equiv` (9 heads) | 32 | 4,423,680 | 4,423,680 | 4,468,736 | +1.02% |
| `cache_mha_equiv` (9 heads) | 128 | 17,694,720 | 17,694,720 | 17,727,488 | +0.19% |
| `cache_mha_equiv` (9 heads) | 512 | 70,778,880 | 70,778,880 | 70,815,744 | +0.05% |
| `cache_mha_equiv` (9 heads) | 1024 | 141,557,760 | 141,557,760 | 141,594,624 | +0.03% |
| `cache_mha_equiv` (9 heads) | 2048 | 283,115,520 | 283,115,520 | 283,152,384 | +0.01% |

- **Answer (Byte Ratio & GQA Group Size):** At every context length, `analytic_bytes` matches `tensor_bytes` identically (`100%` exact), and `rss_delta_bytes` falls within `+0.01%` to `+2.78%` of `tensor_bytes` (well within the `15%` margin). The exact byte ratio of `cache_mha_equiv` to `cache_gqa` is **`3.0` (`3.0x`)** (e.g., `283,115,520 / 94,371,840 = 3.0` at 2048 tokens, saving `188.74 MB` per sequence), which **matches the GQA group size (`q_heads / kv_heads = 9 / 3 = 3`) identically**.

![KV Cache Memory Scaling](kv_memory_scaling.png)

---

## 4. Decode Step Latency Slope vs. Position & 20% Degradation Threshold

Fitting a linear regression across the per-position median `step_ms` of `cache_gqa` over the full `32..2175` position sweep in [decode.csv](decode.csv):

- **Slope (`cache_gqa`)**: **`0.009204 ms/token`** (**`9.204 ms` per 1,000 tokens**), with linear intercept `27.766 ms`.
- **Slope (`cache_mha_equiv`)**: **`0.005141 ms/token`** (**`5.141 ms` per 1,000 tokens**), with linear intercept `28.391 ms`.
- **Baseline at Position 32 (`cache_gqa`)**: `27.716 ms` (`+20%` threshold = `27.716 * 1.20 = 33.259 ms`).
- **Position reaching 20% higher than Position 32 (`cache_gqa`)**:
  - **Linear trendline crossing**: **position `597`** (`(33.259 - 27.766) / 0.009204 = 596.75`).
  - **First individual position median ≥ `33.259 ms`**: **position `174`** (isolated jitter/cache-miss spike at `33.61 ms`), while sustained context-bucket medians exceed `33.259 ms` starting at the **`prompt_len=512` sweep (`position 512`, median `36.20 ms`)** and remain consistently above `33.26 ms` at `1024` (`33.89 ms`) and `2048` (`47.51 ms`).

### Engineering Note on Eager `cache_gqa` vs `cache_mha_equiv` Latency on CPU
While `cache_gqa` cuts KV cache RAM by **3.0x** (`94.4 MB` vs `283.1 MB` at 2048 tokens), at `prompt_len=2048` our eager PyTorch CPU implementation measured `cache_gqa` at `47.51 ms` vs `cache_mha_equiv` at `38.68 ms`. Inspecting the tensor layout explains why: slicing `cache_tensor[layer_idx, 0, :, :end_pos, :]` along `max_ctx` produces a strided non-contiguous view, so `repeat_kv_heads` (`.expand().reshape(...)`) materializes a temporary 3x-expanded `[1, 9, seq_len, 64]` buffer (`~141 MB` across 30 layers at 2048 tokens) on every single decode step before `scaled_dot_product_attention` runs. Production inference engines (e.g., FlashAttention / PagedAttention) fuse GQA head broadcasting inside SRAM/registers so DRAM reads drop by the full `3x` GQA factor without temporary allocation overhead.
