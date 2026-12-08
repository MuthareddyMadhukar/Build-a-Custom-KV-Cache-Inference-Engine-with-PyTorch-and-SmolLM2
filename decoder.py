"""Custom from-scratch SmolLM2-135M decoder with explicit KV cache, RoPE, and GQA.

This module implements autoregressive prefill and decode steps directly using
PyTorch tensor primitives without calling HuggingFace's model.forward() or
model.generate().
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Apply Root Mean Square Layer Normalization in float32 for numerical stability."""
    input_dtype = x.dtype
    x_fp32 = x.to(torch.float32)
    variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    x_normed = x_fp32 * torch.rsqrt(variance + eps)
    return weight * x_normed.to(input_dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input tensor (Llama non-interleaved RoPE)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    position_ids: torch.Tensor,
    rope_theta: float = 100000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Positional Embeddings (RoPE) to query and key tensors.

    Args:
        q: Query tensor of shape [batch, q_heads, seq_len, head_dim].
        k: Key tensor of shape [batch, kv_heads, seq_len, head_dim].
        position_ids: Position indices of shape [batch, seq_len] or [seq_len].
        rope_theta: Base frequency for rotary embeddings (SmolLM2 uses 100000.0).

    Returns:
        Tuple of rotated (q, k) tensors with the same shapes and dtypes as inputs.
    """
    head_dim = q.shape[-1]
    device = q.device
    dtype = q.dtype

    if position_ids.dim() == 1:
        position_ids = position_ids.unsqueeze(0)

    inv_freq = 1.0 / (
        rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    # freqs: [batch, seq_len, head_dim // 2]
    freqs = position_ids.unsqueeze(-1).to(torch.float32) * inv_freq.view(1, 1, -1)
    emb = torch.cat((freqs, freqs), dim=-1)  # [batch, seq_len, head_dim]
    cos = emb.cos().unsqueeze(1).to(dtype)  # [batch, 1, seq_len, head_dim]
    sin = emb.sin().unsqueeze(1).to(dtype)  # [batch, 1, seq_len, head_dim]

    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot


def repeat_kv_heads(kv: torch.Tensor, target_heads: int) -> torch.Tensor:
    """Expand KV heads [batch, kv_heads, seq_len, head_dim] to match query heads."""
    batch, kv_heads, seq_len, head_dim = kv.shape
    if kv_heads == target_heads:
        return kv
    if target_heads % kv_heads != 0:
        raise ValueError(
            f"target_heads ({target_heads}) must be divisible by kv_heads ({kv_heads})"
        )
    group_size = target_heads // kv_heads
    return (
        kv.unsqueeze(2)
        .expand(batch, kv_heads, group_size, seq_len, head_dim)
        .reshape(batch, target_heads, seq_len, head_dim)
    )


def gqa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Compute Grouped-Query Attention by expanding KV heads to match Q heads.

    Args:
        q: Query tensor of shape [batch, q_heads, q_len, head_dim].
        k: Key tensor of shape [batch, kv_heads, kv_len, head_dim].
        v: Value tensor of shape [batch, kv_heads, kv_len, head_dim].
        mask: Optional additive attention mask broadcastable to [batch, q_heads, q_len, kv_len].
        is_causal: Whether to apply causal masking when mask is None and q_len == kv_len > 1.

    Returns:
        Attention output of shape [batch, q_heads, q_len, head_dim].
    """
    q_heads = q.shape[1]

    k_expanded = repeat_kv_heads(k, q_heads)
    v_expanded = repeat_kv_heads(v, q_heads)

    return F.scaled_dot_product_attention(
        q,
        k_expanded,
        v_expanded,
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=is_causal if mask is None else False,
    )


@dataclass
class ExplicitKVCache:
    """Explicit 5D tensor KV cache with shape [layers, 2, kv_heads, max_ctx, head_dim]."""

    tensor: torch.Tensor
    seq_len: int = 0

    @classmethod
    def allocate(
        cls,
        num_layers: int,
        num_cache_kv_heads: int,
        max_context_length: int,
        head_dim: int,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        zero_init: bool = True,
    ) -> "ExplicitKVCache":
        """Allocate the explicit KV cache tensor using PyTorch primitives."""
        shape = (num_layers, 2, num_cache_kv_heads, max_context_length, head_dim)
        if zero_init:
            tensor = torch.zeros(shape, dtype=dtype, device=device)
        else:
            tensor = torch.empty(shape, dtype=dtype, device=device)
        return cls(tensor=tensor, seq_len=0)

    @property
    def tensor_bytes(self) -> int:
        """Exact byte footprint of the underlying cache tensor."""
        return self.tensor.element_size() * self.tensor.nelement()


def build_causal_mask(
    q_len: int,
    kv_len: int,
    start_pos: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Construct an additive causal mask for q_len queries attending to kv_len keys."""
    if q_len <= 1:
        return None
    q_pos = torch.arange(start_pos, start_pos + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(0, kv_len, device=device).unsqueeze(0)
    mask = torch.where(
        k_pos <= q_pos,
        torch.zeros((q_len, kv_len), dtype=dtype, device=device),
        torch.full((q_len, kv_len), float("-inf"), dtype=dtype, device=device),
    )
    return mask.unsqueeze(0).unsqueeze(0)


class CustomSmolLM2Decoder:
    """From-scratch autoregressive decoder for SmolLM2-135M using raw state_dict weights."""

    def __init__(self, state_dict: Dict[str, torch.Tensor], config: Dict[str, Any]) -> None:
        self.layers: int = int(config["num_hidden_layers"])
        self.q_heads: int = int(config["num_attention_heads"])
        self.kv_heads: int = int(config["num_key_value_heads"])
        self.hidden_size: int = int(config["hidden_size"])
        self.head_dim: int = int(
            config.get("head_dim") or (self.hidden_size // self.q_heads)
        )
        self.rms_norm_eps: float = float(config.get("rms_norm_eps", 1e-5))

        rope_params = config.get("rope_parameters") or {}
        self.rope_theta: float = float(
            config.get("rope_theta", rope_params.get("rope_theta", 100000.0))
        )

        # Embedding and final norm / LM head weights
        self.embed_tokens: torch.Tensor = state_dict["model.embed_tokens.weight"]
        self.final_norm_weight: torch.Tensor = state_dict["model.norm.weight"]
        self.lm_head_weight: torch.Tensor = state_dict.get(
            "lm_head.weight", self.embed_tokens
        )

        # Per-layer weights extracted directly from state_dict
        self.layer_weights = []
        for idx in range(self.layers):
            prefix = f"model.layers.{idx}"
            self.layer_weights.append(
                {
                    "input_layernorm": state_dict[f"{prefix}.input_layernorm.weight"],
                    "q_proj": state_dict[f"{prefix}.self_attn.q_proj.weight"],
                    "k_proj": state_dict[f"{prefix}.self_attn.k_proj.weight"],
                    "v_proj": state_dict[f"{prefix}.self_attn.v_proj.weight"],
                    "o_proj": state_dict[f"{prefix}.self_attn.o_proj.weight"],
                    "post_attention_layernorm": state_dict[
                        f"{prefix}.post_attention_layernorm.weight"
                    ],
                    "gate_proj": state_dict[f"{prefix}.mlp.gate_proj.weight"],
                    "up_proj": state_dict[f"{prefix}.mlp.up_proj.weight"],
                    "down_proj": state_dict[f"{prefix}.mlp.down_proj.weight"],
                }
            )

    def allocate_cache(
        self,
        max_context_length: int,
        expand_mha: bool = False,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
        zero_init: bool = True,
    ) -> ExplicitKVCache:
        """Allocate an explicit KV cache tensor for either GQA or MHA-equivalent mode."""
        cache_heads = self.q_heads if expand_mha else self.kv_heads
        return ExplicitKVCache.allocate(
            num_layers=self.layers,
            num_cache_kv_heads=cache_heads,
            max_context_length=max_context_length,
            head_dim=self.head_dim,
            dtype=dtype,
            device=device,
            zero_init=zero_init,
        )

    def forward_step(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        kv_cache: Optional[ExplicitKVCache | torch.Tensor] = None,
        use_cache: bool = True,
        expand_mha: bool = False,
    ) -> Tuple[torch.Tensor, Optional[ExplicitKVCache | torch.Tensor]]:
        """Execute a single prefill or decode forward step.

        Args:
            input_ids: Token IDs of shape [batch, seq_len] (batch=1 when using cache).
            position_ids: Position IDs of shape [batch, seq_len].
            kv_cache: Optional ExplicitKVCache (or raw 5D cache tensor).
            use_cache: If True, write K/V to cache and read full historical K/V.
            expand_mha: If True, deliberately expand K/V to q_heads before writing to cache.

        Returns:
            Tuple of (next_token_logits [batch, vocab_size], updated_cache).
        """
        batch, seq_len = input_ids.shape
        if use_cache and batch != 1:
            raise ValueError(f"Cached execution expects batch=1, got batch={batch}")

        hidden_states = F.embedding(input_ids, self.embed_tokens)

        cache_tensor: Optional[torch.Tensor] = None
        start_pos = int(position_ids[0, 0].item()) if position_ids.dim() == 2 else int(position_ids[0].item())
        end_pos = start_pos + seq_len

        if use_cache:
            if kv_cache is None:
                raise ValueError("kv_cache must be provided when use_cache=True")
            cache_tensor = (
                kv_cache.tensor if isinstance(kv_cache, ExplicitKVCache) else kv_cache
            )
            use_causal = seq_len > 1 and start_pos == 0
            mask = (
                None
                if (seq_len == 1 or use_causal)
                else build_causal_mask(
                    q_len=seq_len,
                    kv_len=end_pos,
                    start_pos=start_pos,
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            )
        else:
            use_causal = seq_len > 1
            mask = None

        for layer_idx, w in enumerate(self.layer_weights):
            residual = hidden_states
            normed = rms_norm(hidden_states, w["input_layernorm"], self.rms_norm_eps)

            q = F.linear(normed, w["q_proj"]).view(
                batch, seq_len, self.q_heads, self.head_dim
            ).transpose(1, 2)
            k = F.linear(normed, w["k_proj"]).view(
                batch, seq_len, self.kv_heads, self.head_dim
            ).transpose(1, 2)
            v = F.linear(normed, w["v_proj"]).view(
                batch, seq_len, self.kv_heads, self.head_dim
            ).transpose(1, 2)

            q, k = apply_rope(q, k, position_ids, rope_theta=self.rope_theta)

            if use_cache:
                assert cache_tensor is not None
                k_to_store = repeat_kv_heads(k, self.q_heads) if expand_mha else k
                v_to_store = repeat_kv_heads(v, self.q_heads) if expand_mha else v

                # Manual tensor indexing into [layers, 2, kv_heads, max_ctx, head_dim]
                cache_tensor[layer_idx, 0, :, start_pos:end_pos, :] = k_to_store[0]
                cache_tensor[layer_idx, 1, :, start_pos:end_pos, :] = v_to_store[0]

                k_attn = cache_tensor[layer_idx, 0, :, :end_pos, :].unsqueeze(0)
                v_attn = cache_tensor[layer_idx, 1, :, :end_pos, :].unsqueeze(0)
            else:
                k_attn = k
                v_attn = v

            attn_out = gqa_attention(q, k_attn, v_attn, mask=mask, is_causal=use_causal)
            attn_out = (
                attn_out.transpose(1, 2)
                .contiguous()
                .view(batch, seq_len, self.q_heads * self.head_dim)
            )
            hidden_states = residual + F.linear(attn_out, w["o_proj"])

            # SwiGLU MLP block
            residual = hidden_states
            mlp_in = rms_norm(
                hidden_states, w["post_attention_layernorm"], self.rms_norm_eps
            )
            gate = F.linear(mlp_in, w["gate_proj"])
            up = F.linear(mlp_in, w["up_proj"])
            mlp_out = F.linear(F.silu(gate) * up, w["down_proj"])
            hidden_states = residual + mlp_out

        if use_cache and isinstance(kv_cache, ExplicitKVCache):
            kv_cache.seq_len = end_pos

        # Compute next-token logits for the final token position
        last_hidden = rms_norm(
            hidden_states[:, -1, :], self.final_norm_weight, self.rms_norm_eps
        )
        logits = F.linear(last_hidden, self.lm_head_weight)
        return logits, kv_cache

    def prefill(
        self,
        prompt_ids: torch.Tensor,
        kv_cache: ExplicitKVCache,
        expand_mha: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        """Process the prompt tokens, populate the KV cache, and return logits + next token."""
        seq_len = prompt_ids.shape[1]
        position_ids = torch.arange(0, seq_len, device=prompt_ids.device).unsqueeze(0)
        logits, _ = self.forward_step(
            prompt_ids,
            position_ids,
            kv_cache=kv_cache,
            use_cache=True,
            expand_mha=expand_mha,
        )
        next_token = int(torch.argmax(logits, dim=-1).item())
        return logits, next_token

    def decode_step(
        self,
        token_id: int,
        position: int,
        kv_cache: ExplicitKVCache,
        expand_mha: bool = False,
    ) -> Tuple[torch.Tensor, int]:
        """Process a single decode token at `position`, append to cache, and return next token."""
        device = self.embed_tokens.device
        input_ids = torch.tensor([[token_id]], dtype=torch.long, device=device)
        position_ids = torch.tensor([[position]], dtype=torch.long, device=device)
        logits, _ = self.forward_step(
            input_ids,
            position_ids,
            kv_cache=kv_cache,
            use_cache=True,
            expand_mha=expand_mha,
        )
        next_token = int(torch.argmax(logits, dim=-1).item())
        return logits, next_token
