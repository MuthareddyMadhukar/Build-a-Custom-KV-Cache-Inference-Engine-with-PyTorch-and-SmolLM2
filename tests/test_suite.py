"""Unit and contract tests for CustomSmolLM2Decoder and generated benchmark artifacts."""

from __future__ import annotations

import ast
import csv
import json
import re
from pathlib import Path

import pytest
import torch

from decoder import (
    CustomSmolLM2Decoder,
    ExplicitKVCache,
    apply_rope,
    gqa_attention,
    repeat_kv_heads,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _make_tiny_decoder_config() -> dict:
    return {
        "num_hidden_layers": 2,
        "num_attention_heads": 6,
        "num_key_value_heads": 2,
        "hidden_size": 48,
        "head_dim": 8,
        "vocab_size": 32,
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_theta": 100000.0},
    }


def _make_tiny_state_dict(cfg: dict) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    h = cfg["hidden_size"]
    q_dim = cfg["num_attention_heads"] * cfg["head_dim"]
    kv_dim = cfg["num_key_value_heads"] * cfg["head_dim"]
    inter = 96
    sd: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(cfg["vocab_size"], h) * 0.02,
        "model.norm.weight": torch.ones(h),
        "lm_head.weight": torch.randn(cfg["vocab_size"], h) * 0.02,
    }
    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}"
        sd[f"{p}.input_layernorm.weight"] = torch.ones(h)
        sd[f"{p}.self_attn.q_proj.weight"] = torch.randn(q_dim, h) * 0.02
        sd[f"{p}.self_attn.k_proj.weight"] = torch.randn(kv_dim, h) * 0.02
        sd[f"{p}.self_attn.v_proj.weight"] = torch.randn(kv_dim, h) * 0.02
        sd[f"{p}.self_attn.o_proj.weight"] = torch.randn(h, q_dim) * 0.02
        sd[f"{p}.post_attention_layernorm.weight"] = torch.ones(h)
        sd[f"{p}.mlp.gate_proj.weight"] = torch.randn(inter, h) * 0.02
        sd[f"{p}.mlp.up_proj.weight"] = torch.randn(inter, h) * 0.02
        sd[f"{p}.mlp.down_proj.weight"] = torch.randn(h, inter) * 0.02
    return sd


def test_rope_preserves_shape_and_norm() -> None:
    q = torch.randn(1, 9, 5, 64)
    k = torch.randn(1, 3, 5, 64)
    pos = torch.arange(5).unsqueeze(0)
    q_rot, k_rot = apply_rope(q, k, pos)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape
    # RoPE is an orthogonal rotation: per-head vector norms are preserved
    assert torch.allclose(q.norm(dim=-1), q_rot.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k.norm(dim=-1), k_rot.norm(dim=-1), atol=1e-5)
    # Position 0 must be an identity rotation (cos=1, sin=0)
    assert torch.allclose(q[:, :, 0, :], q_rot[:, :, 0, :], atol=1e-6)


def test_gqa_attention_broadcasting_and_equivalence() -> None:
    torch.manual_seed(1)
    q = torch.randn(1, 9, 4, 64)
    k = torch.randn(1, 3, 6, 64)
    v = torch.randn(1, 3, 6, 64)

    out_gqa = gqa_attention(q, k, v, mask=None)
    k_rep = repeat_kv_heads(k, 9)
    v_rep = repeat_kv_heads(v, 9)
    out_mha = gqa_attention(q, k_rep, v_rep, mask=None)

    assert out_gqa.shape == (1, 9, 4, 64)
    assert torch.allclose(out_gqa, out_mha, atol=1e-6)


def test_tiny_decoder_cache_vs_nocache_equivalence() -> None:
    cfg = _make_tiny_decoder_config()
    sd = _make_tiny_state_dict(cfg)
    dec = CustomSmolLM2Decoder(sd, cfg)

    prompt = torch.tensor([[1, 5, 9, 3]], dtype=torch.long)
    cache_gqa = dec.allocate_cache(16, expand_mha=False)
    cache_mha = dec.allocate_cache(16, expand_mha=True)
    assert cache_gqa.tensor.shape == (2, 2, 2, 16, 8)
    assert cache_mha.tensor.shape == (2, 2, 6, 16, 8)

    with torch.inference_mode():
        l1, t1 = dec.prefill(prompt, cache_gqa, expand_mha=False)
        l1_mha, _ = dec.prefill(prompt, cache_mha, expand_mha=True)
        l1_nc, _ = dec.forward_step(
            prompt, torch.arange(prompt.shape[1]).unsqueeze(0), use_cache=False
        )
        assert torch.allclose(l1, l1_nc, atol=1e-5)
        assert torch.allclose(l1, l1_mha, atol=1e-5)

        l2, _ = dec.decode_step(t1, 4, cache_gqa, expand_mha=False)
        l2_mha, _ = dec.decode_step(t1, 4, cache_mha, expand_mha=True)
        full = torch.cat([prompt, torch.tensor([[t1]])], dim=1)
        l2_nc, _ = dec.forward_step(
            full, torch.arange(full.shape[1]).unsqueeze(0), use_cache=False
        )
        assert torch.allclose(l2, l2_nc, atol=1e-5)
        assert torch.allclose(l2, l2_mha, atol=1e-5)


def test_ast_and_static_constraints() -> None:
    src = (ROOT / "decoder.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    # No .generate() anywhere in decoder.py or bench.py
    for fname in ["decoder.py", "bench.py"]:
        fsrc = (ROOT / fname).read_text(encoding="utf-8")
        ftree = ast.parse(fsrc)
        for node in ast.walk(ftree):
            if isinstance(node, ast.Attribute):
                assert node.attr != "generate", f"{fname} must not call .generate()"

    # Must contain cos/sin RoPE math and manual cache tensor indexing
    assert ".cos()" in src and ".sin()" in src
    assert "torch.zeros(" in src or "torch.empty(" in src
    assert "cache_tensor[" in src


def test_env_example_format() -> None:
    env_path = ROOT / ".env.example"
    assert env_path.exists()
    lines = [
        ln.strip()
        for ln in env_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(lines) >= 4
    keys = set()
    for ln in lines:
        assert re.match(r"^[A-Z0-9_]+=.*$", ln), f"Invalid KEY=VALUE line: {ln}"
        keys.add(ln.split("=", 1)[0])
    assert {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "HF_HOME"}.issubset(keys)


def test_results_contracts() -> None:
    # 1. config_used.json
    cfg_path = RESULTS / "config_used.json"
    assert cfg_path.exists()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert set(cfg.keys()) == {
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
    }
    assert cfg == {
        "num_hidden_layers": 30,
        "num_attention_heads": 9,
        "num_key_value_heads": 3,
        "head_dim": 64,
    }

    # 2. parity.csv
    parity_path = RESULTS / "parity.csv"
    assert parity_path.exists()
    with parity_path.open("r", encoding="utf-8") as f:
        prows = list(csv.DictReader(f))
    assert len(prows) == 100
    assert list(prows[0].keys()) == ["prompt_id", "step", "max_abs_diff", "argmax_match"]
    for r in prows:
        assert float(r["max_abs_diff"]) < 1e-3
        assert int(r["argmax_match"]) == 1

    # 3. memory.csv
    mem_path = RESULTS / "memory.csv"
    assert mem_path.exists()
    with mem_path.open("r", encoding="utf-8") as f:
        mrows = list(csv.DictReader(f))
    assert len(mrows) == 10
    assert list(mrows[0].keys()) == [
        "arm",
        "tokens",
        "analytic_bytes",
        "tensor_bytes",
        "rss_delta_bytes",
    ]
    for r in mrows:
        analytic = int(r["analytic_bytes"])
        tensor_b = int(r["tensor_bytes"])
        rss_b = int(r["rss_delta_bytes"])
        assert analytic == tensor_b
        assert abs(rss_b - tensor_b) / tensor_b <= 0.15

    # 4. induced_bug.log
    bug_path = RESULTS / "induced_bug.log"
    assert bug_path.exists()
    bug_txt = bug_path.read_text(encoding="utf-8")
    assert re.search(r"diverges at step \d+", bug_txt)

    # 5. machine.txt, htop_screenshot.png, writeup.md, and decode.csv contracts
    assert (RESULTS / "machine.txt").exists()
    assert (RESULTS / "htop_screenshot.png").exists()
    assert (RESULTS / "htop_screenshot.png").stat().st_size > 1000

    writeup_path = RESULTS / "writeup.md"
    assert writeup_path.exists()
    wtxt = writeup_path.read_text(encoding="utf-8").lower()
    assert "speedup" in wtxt and "ratio" in wtxt and "slope" in wtxt and "512" in wtxt

    decode_path = RESULTS / "decode.csv"
    assert decode_path.exists()
    with decode_path.open("r", encoding="utf-8") as f:
        drows = list(csv.DictReader(f))
    assert len(drows) == 3 * 5 * 128 * 3
    assert list(drows[0].keys()) == [
        "arm",
        "prompt_len",
        "position",
        "step_ms",
        "threads",
        "repeat",
    ]
    seen_runs: dict[tuple[str, int, int], list[int]] = {}
    for r in drows:
        key = (r["arm"], int(r["prompt_len"]), int(r["repeat"]))
        seen_runs.setdefault(key, []).append(int(r["position"]))
        assert float(r["step_ms"]) > 0.0
        assert int(r["threads"]) >= 1
    assert len(seen_runs) == 3 * 5 * 3
    for (arm, plen, rep), positions in seen_runs.items():
        assert positions == list(range(plen, plen + 128)), (
            f"Non-sequential positions for {(arm, plen, rep)}"
        )

    # 6. Docker / Compose / Makefile presence
    assert (ROOT / "Dockerfile").exists()
    assert (ROOT / "docker-compose.yml").exists()
    assert (ROOT / "Makefile").exists()
