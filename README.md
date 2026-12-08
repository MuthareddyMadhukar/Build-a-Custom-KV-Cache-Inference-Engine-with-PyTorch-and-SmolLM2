# Custom KV Cache Inference Engine with PyTorch & SmolLM2-135M

A from-scratch autoregressive inference engine for [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) built directly on PyTorch tensor primitives—bypassing `transformers` forward passes and `model.generate()`—to empirically verify KV cache memory arithmetic, Grouped-Query Attention (GQA), Rotary Positional Embeddings (RoPE), and decode step latency scaling across context lengths.

---

## Architecture & Data Flow

```mermaid
graph TD
    A["Input Token IDs + Position IDs"] --> B["Token Embedding (vocab=49152, d=576)"]
    B --> C["30x Transformer Blocks (RMSNorm -> Q/K/V Proj)"]
    C --> D["apply_rope(q, k, position_ids, theta=100000)"]
    D --> E{"use_cache?"}
    E -- "False (no_cache)" --> F["Recompute Full Sequence [0..T]"]
    E -- "True (cache_gqa / cache_mha_equiv)" --> G["Write K/V to Cache Tensor [layers, 2, heads, max_ctx, 64]"]
    G --> H["Read Full Historical K/V Slice [:T+1]"]
    F --> I["gqa_attention(q, k, v) with KV Head Broadcast"]
    H --> I
    I --> J["O Proj + Residual + SwiGLU MLP + Final RMSNorm"]
    J --> K["LM Head Logits [batch, vocab_size] -> Greedy Next Token"]
```

**The Bandwidth-Bound Hop (`G -> H -> I`):** During prefill, all prompt tokens are projected and attended in parallel (compute-bound). During single-token decode, QKV/MLP projections operate on `[1, 576]`, but step `I` must read the entire historical KV slice `[:T+1]` across all 30 layers from DRAM into CPU cache on every token—making decode step latency scale linearly with context length `T` (`+9.20 ms / 1,000 tokens` for `cache_gqa`).

---

## Practitioner Signals & Measured Findings

- **Explicit KV Retention ([vLLM / Kwon et al.](https://vllm.ai/blog/2023-06-20-vllm)):** *"In the autoregressive decoding process, all the input tokens to the LLM produce their attention key and value tensors, and these tensors are kept in GPU memory to generate next tokens."*
  - **Our Measurement ([results/memory.csv](results/memory.csv)):** Retaining `float32` K/V tensors for `2,048` tokens requires **`94,371,840` bytes (`90.0 MiB`)** with GQA (`3` KV heads) vs **`283,115,520` bytes (`270.0 MiB`)** if expanded to MHA (`9` heads)—an exact **`3.0x`** reduction matching the GQA group size (`9 / 3 = 3`), with isolated RSS deltas tracking `tensor_bytes` within **`0.01%–2.78%`**.
- **KV Cache Read Latency ([Transformer Inference Arithmetic / kipply](https://kipply.github.io/blog/transformer-inference-arithmetic/)):** *"There's another sometimes-significant factor here which is the read time for the kv cache."*
  - **Our Measurement ([results/decode.csv](results/decode.csv)):** While caching eliminates `no_cache`'s quadratic recompute (**`12.78x` speedup at `prompt_len=512`**, **`47.60x` at `prompt_len=2048`**), `cache_gqa` decode latency still rises linearly at **`0.009204 ms/token`** (`9.204 ms / 1k tokens`), crossing **+20% above position 32 (`33.26 ms` vs `27.72 ms`)** at **position `597`** on the linear fit (empirical bucket crossing at `prompt_len=512`, first individual position `174`).
- **Full Quantitative Report:** See [results/writeup.md](results/writeup.md) for tables, plots, and the CPU GQA materialization analysis.

---

## Repository Structure

```text
.
├── decoder.py               # CustomSmolLM2Decoder, apply_rope, gqa_attention, ExplicitKVCache
├── bench.py                 # CLI benchmark suite (--all, --config, --parity, --memory, --decode)
├── inputs/prompts.json      # 5 fixed evaluation prompts for logit parity
├── scripts/
│   ├── plot_results.py      # Generates latency/memory plots & summary regression metrics
│   └── capture_htop_monitor.py  # Captures live psutil CPU/thread telemetry during 2048-token run
├── tests/test_suite.py      # Unit, AST/static, env, and results/*.csv contract tests
├── results/                 # All generated artifacts, logs, plots, and writeup
├── Dockerfile               # Reproducible Python 3.12 CPU container
├── docker-compose.yml       # Full suite orchestration + healthcheck + ./results mount
├── .env.example             # Threading & HuggingFace cache configuration
└── Makefile                 # make up / bench / parity / memory / decode / plot / test
```

---

## Quickstart

### Option 1: Local Python (`uv` / `venv`)
```bash
pip install -r requirements.txt
# Run complete benchmark suite (config, parity, memory, 5,760-step decode sweep) + plots
python bench.py --all
python scripts/plot_results.py
pytest -v tests
```
Or via Make:
```bash
make bench
make test
```

### Option 2: Docker Compose
```bash
cp .env.example .env
docker compose up --build --abort-on-container-exit
```
`docker-compose.yml` mounts `./results:/app/results`, caches HuggingFace weights in a named volume (`hf_cache`), executes `bench.py --all`, generates plots, runs `pytest`, and verifies output artifacts via a container healthcheck.

---

## Experiment Design & Systems Discipline

- **Control vs. Treatment:** Every arm (`no_cache` baseline, `cache_gqa` native 3-head cache, `cache_mha_equiv` 9-head ablation) uses identical deterministic prompts (`seed=42`), `float32` precision, and `torch.set_num_threads(6)` (`threads` column in [results/decode.csv](results/decode.csv)).
- **SLOs vs. Raw Capacity:** Capacity without correctness is invalid—every decode path is gated by [results/parity.csv](results/parity.csv) requiring `max_abs_diff < 1e-3` and `100%` `argmax_match` over 100 steps.
- **Failure Injection:** An off-by-one cache write bug (`token t -> slot t - 1`) was injected, verified to diverge at **step 2** (`max_abs_diff` spike up to `17.51`, 17 argmax mismatches), logged to [results/induced_bug.log](results/induced_bug.log), and cleanly reverted.
- **Artifact-First Verification:** All CSV schemas, config keys, AST restrictions (no `.generate()` in `decoder.py`), and `.env.example` formats are enforced automatically by [tests/test_suite.py](tests/test_suite.py).

---

## Requirement Verification Checklist

| Requirement ID | Description | Verification Artifact |
|---|---|---|
| `config-extraction` | Dynamic extraction of layers, Q/KV heads, `head_dim` | [results/config_used.json](results/config_used.json) |
| `parity-check` | 5 prompts × 20 steps, `max_abs_diff=4.387e-05 < 1e-3`, `100/100` match | [results/parity.csv](results/parity.csv) |
| `decode-benchmark` | 3 arms × 5 lengths × 128 tokens × 3 repeats (`5,760` rows) | [results/decode.csv](results/decode.csv) |
| `memory-benchmark` | Analytic vs `tensor_bytes` (exact) & RSS delta (`<= 2.78%` diff) | [results/memory.csv](results/memory.csv) |
| `induced-bug-log` | Off-by-one cache write (`t -> t-1`) `diverges at step 2` | [results/induced_bug.log](results/induced_bug.log) |
| `analytical-writeup` | `12.78x` speedup @512, `3.0x` byte ratio, `9.204 ms/1k` slope, pos `597` | [results/writeup.md](results/writeup.md) |
| `docker-compose-setup` | Containerized full pipeline with `./results` volume & healthcheck | [docker-compose.yml](docker-compose.yml), [Dockerfile](Dockerfile) |
| `env-example-file` | Threading (`OMP/MKL/TORCH_NUM_THREADS`) & `HF_HOME` `KEY=VALUE` pairs | [.env.example](.env.example) |
| `hardware-verification` | Machine specs + live 6-thread `psutil` `htop` snapshot during 2048 run | [results/machine.txt](results/machine.txt), [results/htop_screenshot.png](results/htop_screenshot.png) |
| `code-modularity` | Custom RoPE, GQA broadcast, explicit cache indexing, no `.generate()`, tests | [decoder.py](decoder.py), [bench.py](bench.py), [tests/test_suite.py](tests/test_suite.py) |
