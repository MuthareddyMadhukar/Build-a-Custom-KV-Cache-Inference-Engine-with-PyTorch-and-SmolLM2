"""Benchmarking harness for CustomSmolLM2Decoder.

Produces:
- results/config_used.json
- results/parity.csv
- results/decode.csv
- results/memory.csv
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import psutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from decoder import CustomSmolLM2Decoder

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
DEFAULT_PROMPT_LENS = [32, 128, 512, 1024, 2048]
DEFAULT_GEN_TOKENS = 128
DEFAULT_REPEATS = 3
DEFAULT_PARITY_STEPS = 20
DEFAULT_ARMS = ["no_cache", "cache_gqa", "cache_mha_equiv"]


@dataclass
class RunConfig:
    """Validated configuration for a benchmark sweep."""

    seed: int = 42
    threads: int = 6
    gen_tokens: int = DEFAULT_GEN_TOKENS
    repeats: int = DEFAULT_REPEATS
    prompt_lens: Tuple[int, ...] = tuple(DEFAULT_PROMPT_LENS)

    def __post_init__(self) -> None:
        if self.threads < 1:
            raise ValueError("threads must be >= 1")
        if self.gen_tokens < 1:
            raise ValueError("gen_tokens must be >= 1")
        if self.repeats < 1:
            raise ValueError("repeats must be >= 1")
        if any(p < 1 for p in self.prompt_lens):
            raise ValueError("all prompt lengths must be >= 1")


def write_csv(rows: Iterable[Dict[str, Any]], fieldnames: Sequence[str], path: Path) -> None:
    """Persist rows to CSV with a deterministic header order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def extract_and_save_config(model_id: str, out_path: Path) -> Dict[str, Any]:
    """Load HF config.json dynamically and export required architecture fields."""
    hf_config = AutoConfig.from_pretrained(model_id).to_dict()
    num_layers = int(hf_config["num_hidden_layers"])
    num_q_heads = int(hf_config["num_attention_heads"])
    num_kv_heads = int(hf_config["num_key_value_heads"])
    head_dim = int(hf_config.get("head_dim") or (hf_config["hidden_size"] // num_q_heads))

    exported = {
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_q_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(exported, indent=2) + "\n", encoding="utf-8")
    return hf_config


def load_model_and_tokenizer(model_id: str):
    """Load SmolLM2-135M weights (for raw state_dict) and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    ref_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    ref_model.eval()
    return ref_model, tokenizer


def run_parity(
    decoder: CustomSmolLM2Decoder,
    ref_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts_path: Path,
    out_path: Path,
    steps: int = DEFAULT_PARITY_STEPS,
) -> List[Dict[str, Any]]:
    """Verify greedy next-token logits match reference transformers over 5 prompts x 20 steps."""
    prompts = json.loads(prompts_path.read_text(encoding="utf-8"))
    rows: List[Dict[str, Any]] = []
    max_ctx = 512

    with torch.inference_mode():
        for entry in prompts:
            prompt_id = entry["prompt_id"]
            input_ids = tokenizer(entry["text"], return_tensors="pt")["input_ids"]
            prompt_len = input_ids.shape[1]
            if prompt_len + steps > max_ctx:
                max_ctx = prompt_len + steps

            cache = decoder.allocate_cache(max_context_length=max_ctx, expand_mha=False)
            seq_ref = input_ids.clone()

            # Step 1: Prefill prompt
            custom_logits, custom_tok = decoder.prefill(input_ids, cache)
            ref_logits = ref_model(seq_ref, use_cache=False).logits[:, -1, :]
            ref_tok = int(torch.argmax(ref_logits, dim=-1).item())
            diff = float((custom_logits - ref_logits).abs().max().item())
            rows.append(
                {
                    "prompt_id": prompt_id,
                    "step": 1,
                    "max_abs_diff": f"{diff:.8e}",
                    "argmax_match": int(custom_tok == ref_tok),
                }
            )

            next_tok = ref_tok
            cur_pos = prompt_len
            for step in range(2, steps + 1):
                custom_logits, custom_tok = decoder.decode_step(next_tok, cur_pos, cache)
                seq_ref = torch.cat(
                    [seq_ref, torch.tensor([[next_tok]], dtype=torch.long)], dim=1
                )
                ref_logits = ref_model(seq_ref, use_cache=False).logits[:, -1, :]
                ref_tok = int(torch.argmax(ref_logits, dim=-1).item())
                diff = float((custom_logits - ref_logits).abs().max().item())
                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "step": step,
                        "max_abs_diff": f"{diff:.8e}",
                        "argmax_match": int(custom_tok == ref_tok),
                    }
                )
                next_tok = ref_tok
                cur_pos += 1

    write_csv(
        rows,
        ["prompt_id", "step", "max_abs_diff", "argmax_match"],
        out_path,
    )
    return rows


def _measure_single_allocation(
    layers: int, heads: int, tokens: int, head_dim: int
) -> Dict[str, int]:
    """Measure tensor_bytes and rss_delta_bytes in the current process."""
    # Warm up PyTorch CPU threadpool/allocator before taking RSS baseline
    # so one-time runtime buffers do not inflate the first allocation delta.
    warmup = torch.zeros((256, 1024), dtype=torch.float32)
    warmup += 1.0
    gc.collect()

    proc = psutil.Process(os.getpid())
    base_rss = proc.memory_info().rss
    cache_tensor = torch.zeros(
        (layers, 2, heads, tokens, head_dim), dtype=torch.float32
    )
    target_rss = proc.memory_info().rss

    tensor_bytes = int(cache_tensor.element_size() * cache_tensor.nelement())
    rss_delta_bytes = int(target_rss - base_rss)
    # Keep references alive until after measurement
    _ = warmup.shape[0]
    return {
        "tensor_bytes": tensor_bytes,
        "rss_delta_bytes": rss_delta_bytes,
    }


def run_memory_benchmark(config: Dict[str, Any], out_path: Path) -> List[Dict[str, Any]]:
    """Compare analytic KV cache formula vs tensor_bytes and isolated RSS delta."""
    layers = int(config["num_hidden_layers"])
    q_heads = int(config["num_attention_heads"])
    kv_heads = int(config["num_key_value_heads"])
    head_dim = int(config.get("head_dim") or (config["hidden_size"] // q_heads))
    bytes_per_elem = 4  # float32

    token_counts = [32, 128, 512, 1024, 2048]
    arms = [("cache_gqa", kv_heads), ("cache_mha_equiv", q_heads)]
    rows: List[Dict[str, Any]] = []

    for arm_name, heads in arms:
        for tokens in token_counts:
            analytic_bytes = 2 * bytes_per_elem * layers * heads * head_dim * tokens
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--_measure-mem",
                str(layers),
                str(heads),
                str(tokens),
                str(head_dim),
            ]
            out = subprocess.check_output(cmd, text=True).strip()
            measured = json.loads(out)
            rows.append(
                {
                    "arm": arm_name,
                    "tokens": tokens,
                    "analytic_bytes": analytic_bytes,
                    "tensor_bytes": measured["tensor_bytes"],
                    "rss_delta_bytes": measured["rss_delta_bytes"],
                }
            )

    write_csv(
        rows,
        ["arm", "tokens", "analytic_bytes", "tensor_bytes", "rss_delta_bytes"],
        out_path,
    )
    return rows


def run_decode_benchmark(
    decoder: CustomSmolLM2Decoder,
    cfg: RunConfig,
    arms: Sequence[str],
    out_path: Path,
    vocab_size: int,
) -> List[Dict[str, Any]]:
    """Run context sweep across arms, prompt lengths, and repeats, recording step_ms."""
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)

    # Pre-warm decoder kernels briefly so cold JIT/dispatch doesn't skew repeat 1
    with torch.inference_mode():
        warm_cache = decoder.allocate_cache(max_context_length=16, expand_mha=False)
        warm_ids = torch.randint(10, vocab_size - 10, (1, 8), dtype=torch.long)
        _, warm_tok = decoder.prefill(warm_ids, warm_cache)
        decoder.decode_step(warm_tok, 8, warm_cache)
        del warm_cache

    rows: List[Dict[str, Any]] = []
    # Deterministic synthetic prompt IDs per prompt_len so every arm sees identical workloads
    prompts_by_len = {
        plen: torch.randint(100, vocab_size - 100, (1, plen), dtype=torch.long)
        for plen in cfg.prompt_lens
    }

    with torch.inference_mode():
        for arm in arms:
            for plen in cfg.prompt_lens:
                prompt_ids = prompts_by_len[plen]
                max_ctx = plen + cfg.gen_tokens + 4
                for repeat in range(1, cfg.repeats + 1):
                    print(
                        f"[decode] arm={arm} prompt_len={plen} repeat={repeat}/{cfg.repeats}",
                        flush=True,
                    )
                    if arm == "no_cache":
                        # Prefill step (un-timed, matches prefill phase producing first token)
                        pos_ids = torch.arange(0, plen, dtype=torch.long).unsqueeze(0)
                        logits, _ = decoder.forward_step(
                            prompt_ids, pos_ids, kv_cache=None, use_cache=False
                        )
                        next_tok = int(torch.argmax(logits, dim=-1).item())
                        seq = torch.cat(
                            [prompt_ids, torch.tensor([[next_tok]], dtype=torch.long)],
                            dim=1,
                        )

                        for step_idx in range(cfg.gen_tokens):
                            position = plen + step_idx
                            full_pos = torch.arange(
                                0, seq.shape[1], dtype=torch.long
                            ).unsqueeze(0)
                            t0 = time.perf_counter()
                            logits, _ = decoder.forward_step(
                                seq, full_pos, kv_cache=None, use_cache=False
                            )
                            step_ms = (time.perf_counter() - t0) * 1000.0
                            next_tok = int(torch.argmax(logits, dim=-1).item())
                            rows.append(
                                {
                                    "arm": arm,
                                    "prompt_len": plen,
                                    "position": position,
                                    "step_ms": f"{step_ms:.4f}",
                                    "threads": cfg.threads,
                                    "repeat": repeat,
                                }
                            )
                            seq = torch.cat(
                                [seq, torch.tensor([[next_tok]], dtype=torch.long)],
                                dim=1,
                            )
                    else:
                        expand_mha = arm == "cache_mha_equiv"
                        cache = decoder.allocate_cache(
                            max_context_length=max_ctx, expand_mha=expand_mha
                        )
                        _, next_tok = decoder.prefill(
                            prompt_ids, cache, expand_mha=expand_mha
                        )
                        for step_idx in range(cfg.gen_tokens):
                            position = plen + step_idx
                            t0 = time.perf_counter()
                            _, next_tok = decoder.decode_step(
                                next_tok, position, cache, expand_mha=expand_mha
                            )
                            step_ms = (time.perf_counter() - t0) * 1000.0
                            rows.append(
                                {
                                    "arm": arm,
                                    "prompt_len": plen,
                                    "position": position,
                                    "step_ms": f"{step_ms:.4f}",
                                    "threads": cfg.threads,
                                    "repeat": repeat,
                                }
                            )
                        del cache
                    gc.collect()

    write_csv(
        rows,
        ["arm", "prompt_len", "position", "step_ms", "threads", "repeat"],
        out_path,
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SmolLM2-135M KV Cache Benchmark Suite")
    parser.add_argument("--all", action="store_true", help="Run config, parity, memory, and decode benchmarks")
    parser.add_argument("--config", action="store_true", help="Extract config_used.json")
    parser.add_argument("--parity", action="store_true", help="Run logits parity check")
    parser.add_argument("--memory", action="store_true", help="Run KV cache memory benchmark")
    parser.add_argument("--decode", action="store_true", help="Run decode latency sweep")
    parser.add_argument("--threads", type=int, default=int(os.environ.get("TORCH_NUM_THREADS", "6")))
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--gen-tokens", type=int, default=DEFAULT_GEN_TOKENS)
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=DEFAULT_PROMPT_LENS)
    parser.add_argument("--arms", type=str, nargs="+", default=DEFAULT_ARMS)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--prompts-path", type=Path, default=Path("inputs/prompts.json"))
    parser.add_argument("--_measure-mem", type=int, nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._measure_mem is not None:
        layers, heads, tokens, head_dim = args._measure_mem
        res = _measure_single_allocation(layers, heads, tokens, head_dim)
        print(json.dumps(res))
        return

    if not any([args.all, args.config, args.parity, args.memory, args.decode]):
        args.all = True

    run_cfg = RunConfig(
        threads=args.threads,
        gen_tokens=args.gen_tokens,
        repeats=args.repeats,
        prompt_lens=tuple(args.prompt_lens),
    )
    torch.set_num_threads(run_cfg.threads)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_config = extract_and_save_config(MODEL_ID, out_dir / "config_used.json")
    print(f"[config] Wrote {out_dir / 'config_used.json'}", flush=True)

    if args.all or args.memory:
        mem_rows = run_memory_benchmark(hf_config, out_dir / "memory.csv")
        print(f"[memory] Wrote {len(mem_rows)} rows to {out_dir / 'memory.csv'}", flush=True)

    if args.all or args.parity or args.decode:
        ref_model, tokenizer = load_model_and_tokenizer(MODEL_ID)
        decoder = CustomSmolLM2Decoder(ref_model.state_dict(), hf_config)

        if args.all or args.parity:
            parity_rows = run_parity(
                decoder,
                ref_model,
                tokenizer,
                args.prompts_path,
                out_dir / "parity.csv",
                steps=DEFAULT_PARITY_STEPS,
            )
            max_diff = max(float(r["max_abs_diff"]) for r in parity_rows)
            matches = sum(int(r["argmax_match"]) for r in parity_rows)
            print(
                f"[parity] Wrote {len(parity_rows)} rows | max_abs_diff={max_diff:.3e} | argmax_match={matches}/{len(parity_rows)}",
                flush=True,
            )

        if args.all or args.decode:
            decode_rows = run_decode_benchmark(
                decoder,
                run_cfg,
                args.arms,
                out_dir / "decode.csv",
                vocab_size=int(hf_config["vocab_size"]),
            )
            print(f"[decode] Wrote {len(decode_rows)} rows to {out_dir / 'decode.csv'}", flush=True)


if __name__ == "__main__":
    main()
