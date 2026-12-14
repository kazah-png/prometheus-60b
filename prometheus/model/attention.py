"""Grouped-query attention (4:1) with static and paged KV caches.

Three execution paths, all numerically cross-checked in the test-suite:

* ``sdpa``  — ``torch.nn.functional.scaled_dot_product_attention``; on CUDA this
  dispatches to the FlashAttention-2 / cuDNN / memory-efficient kernels.
* ``eager`` — explicit softmax reference (also the only path for additive masks
  on old torch builds).
* paged    — a block-table cache which mirrors the layout used by the C++
  runtime (``runtime_cpp/include/kv_cache.hpp``).

KV-cache quantisation lives in the C++ runtime; here the cache keeps the model
dtype so training/verification stays exact.  ``kv_cache_bytes`` in the config
gives the Q8 budget used for hardware sizing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrometheusConfig
from .rope import apply_rotary_pos_emb


# --------------------------------------------------------------------------- #
# Caches
# --------------------------------------------------------------------------- #
class StaticKVCache:
    """Dense pre-allocated KV cache: ``[B, kv_heads, max_len, head_dim]`` per layer."""

    def __init__(self, cfg: PrometheusConfig, batch_size: int, max_len: int, device=None, dtype=torch.float32):
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_len = max_len
        self.device = device
        self.dtype = dtype
        self.k: List[torch.Tensor] = [
            torch.zeros(batch_size, cfg.num_key_value_heads, max_len, cfg.head_dim, device=device, dtype=dtype)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.v: List[torch.Tensor] = [
            torch.zeros(batch_size, cfg.num_key_value_heads, max_len, cfg.head_dim, device=device, dtype=dtype)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.lengths: List[int] = [0 for _ in range(cfg.num_hidden_layers)]

    @property
    def seq_len(self) -> int:
        return self.lengths[0]

    def append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.lengths[layer_idx]
        end = start + k.shape[-2]
        if end > self.max_len:
            raise RuntimeError(f"KV cache overflow: {end} > {self.max_len}")
        self.k[layer_idx][:, :, start:end] = k
        self.v[layer_idx][:, :, start:end] = v
        self.lengths[layer_idx] = end
        return self.k[layer_idx][:, :, :end], self.v[layer_idx][:, :, :end]

    def reset(self) -> None:
        for i in range(len(self.lengths)):
            self.lengths[i] = 0

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k) + sum(
            t.numel() * t.element_size() for t in self.v
        )


class PagedKVCache:
    """Block-table KV cache — the same layout the C++ runtime uses.

    Physical storage is a flat pool of ``page_size``-token pages per layer; each
    sequence owns a ``block_table`` row mapping logical page -> physical page.
    This is what makes 262k-token contexts fit on an 8 GB card once the pages
    are Q8-quantised (see ``docs/MEMORY_OFFLOADING.md``).
    """

    def __init__(
        self,
        cfg: PrometheusConfig,
        batch_size: int,
        max_len: int,
        page_size: int = 16,
        device=None,
        dtype=torch.float32,
    ):
        assert max_len % page_size == 0, "max_len must be a multiple of page_size"
        self.cfg = cfg
        self.page_size = page_size
        self.batch_size = batch_size
        self.max_len = max_len
        self.pages_per_seq = max_len // page_size
        self.device = device
        self.dtype = dtype
        # pool: [B * pages_per_seq, kv_heads, page_size, head_dim]
        total_pages = batch_size * self.pages_per_seq
        self.pool_k = [
            torch.zeros(total_pages, cfg.num_key_value_heads, page_size, cfg.head_dim, device=device, dtype=dtype)
            for _ in range(cfg.num_hidden_layers)
        ]
        self.pool_v = [
            torch.zeros(total_pages, cfg.num_key_value_heads, page_size, cfg.head_dim, device=device, dtype=dtype)
            for _ in range(cfg.num_hidden_layers)
        ]
        # Identity page mapping: page j of every sequence maps to its own
        # contiguous physical page.  A production allocator would hand out free
        # pages per sequence (see kv_cache.cpp), but the arithmetic is identical.
        self.block_table = torch.arange(self.pages_per_seq, device=device, dtype=torch.long)
        self.block_table = self.block_table.unsqueeze(0).expand(batch_size, -1).contiguous()
        self.lengths: List[int] = [0 for _ in range(cfg.num_hidden_layers)]

    def append(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = k.shape[-2]
        start = self.lengths[layer_idx]
        end = start + t
        if end > self.max_len:
            raise RuntimeError(f"paged cache overflow: {end} > {self.max_len}")
        for b in range(self.batch_size):
            for off_in in range(t):
                tok = start + off_in
                page, off = divmod(tok, self.page_size)
                phys = b * self.pages_per_seq + int(self.block_table[b, page])
                self.pool_k[layer_idx][phys, :, off] = k[b, :, off_in]
                self.pool_v[layer_idx][phys, :, off] = v[b, :, off_in]
        self.lengths[layer_idx] = end
        return self.gather(layer_idx)

    def gather(self, layer_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        n = self.lengths[layer_idx]
        pages = math.ceil(n / self.page_size)
        kb, vb = [], []
        for b in range(self.batch_size):
            idx = self.block_table[b, :pages] + b * self.pages_per_seq
            # [pages, kvh, page, hd] -> [pages*page, kvh, hd]; a plain reshape
            # here would interleave the head axis into the token axis.
            k = self.pool_k[layer_idx][idx].permute(0, 2, 1, 3).reshape(
                pages * self.page_size, self.cfg.num_key_value_heads, self.cfg.head_dim
            )
            v = self.pool_v[layer_idx][idx].permute(0, 2, 1, 3).reshape(
                pages * self.page_size, self.cfg.num_key_value_heads, self.cfg.head_dim
            )
            kb.append(k[:n].transpose(0, 1))
            vb.append(v[:n].transpose(0, 1))
        return torch.stack(kb, 0), torch.stack(vb, 0)

    @property
    def seq_len(self) -> int:
        return self.lengths[0]

    def reset(self) -> None:
        for i in range(len(self.lengths)):
            self.lengths[i] = 0

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.pool_k) + sum(
            t.numel() * t.element_size() for t in self.pool_v
        )


# --------------------------------------------------------------------------- #
# Attention
# --------------------------------------------------------------------------- #
def eager_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    attn_bias: Optional[torch.Tensor] = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Reference attention: ``softmax(q k^T * scale + bias) v`` in float32.

    ``q``: ``[B, H, Tq, D]``, ``k``/``v``: ``[B, H, Tk, D]``.
    """
    qf = q.float()
    scores = torch.matmul(qf, k.float().transpose(-1, -2)) * scale
    tq, tk = qf.shape[-2], k.shape[-2]
    if is_causal:
        causal = torch.ones(tq, tk, dtype=torch.bool, device=q.device).tril(diagonal=tk - tq)
        scores = scores.masked_fill(~causal, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias.float()
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float()).to(q.dtype)


class _GatherSeq(torch.autograd.Function):
    """Differentiable all-gather along the sequence axis (dim 2 of ``[B, H, T, D]``).

    Backward: every rank's gathered output depends on every rank's shard, so the
    gradient of shard ``r`` is the *sum* over ranks of the gathered gradient's
    chunk ``r`` (all-reduce, then keep the own chunk).  Shards must be equal
    length, which the load-balanced context-parallel split guarantees.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, group) -> torch.Tensor:  # type: ignore[override]
        import torch.distributed as dist

        ctx.group = group
        ctx.world = dist.get_world_size(group)
        ctx.rank = dist.get_rank(group)
        parts = [torch.empty_like(x) for _ in range(ctx.world)]
        dist.all_gather(parts, x.contiguous(), group=group)
        return torch.cat(parts, dim=2)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        import torch.distributed as dist

        grad = grad.contiguous()
        dist.all_reduce(grad, group=ctx.group)
        return grad.chunk(ctx.world, dim=2)[ctx.rank].contiguous(), None


def gather_sequence(x: torch.Tensor, group) -> torch.Tensor:
    return _GatherSeq.apply(x, group)


class GroupedQueryAttention(nn.Module):
    """Causal GQA with QK-norm disabled (DeepSeek-style QK-norm is orthogonal).

    Context parallelism (``cp_group`` set by
    ``prometheus.training.distributed.parallelize_model``): each rank holds a
    load-balanced slice of the sequence; after RoPE (applied with the slice's
    *global* positions) K and V are all-gathered across the CP group, so every
    local query attends over the full sequence.  This is the all-gather CP of
    Llama 3: with GQA the gathered K/V are 1/4 of the hidden size each, and the
    caller supplies the ``[B, 1, T_local, T]`` mask built from global positions
    (``prometheus.training.context_parallel.cp_attention_bias``).
    """

    def __init__(self, cfg: PrometheusConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        bias = cfg.attention_bias
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=bias)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=bias)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=bias)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=bias)
        self.last_attn_weights: Optional[torch.Tensor] = None  # debugging only
        self.cp_group = None  # context-parallel process group (training only)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[object] = None,
        attn_bias: Optional[torch.Tensor] = None,
        use_sdpa: bool = True,
    ) -> torch.Tensor:
        b, t, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # cos/sin are [B, 1, T, D] (or [1, 1, T, D]) — slice to the current chunk.
        cos_t, sin_t = cos[:, :, :t], sin[:, :, :t]
        q, k = apply_rotary_pos_emb(q, k, cos_t, sin_t)

        past_len = 0
        if cache is not None:
            # Per-layer offset: caches append layer-by-layer within one forward,
            # so the *global* seq_len would be stale for layers > 0.
            past_len = (
                cache.lengths[self.layer_idx] if hasattr(cache, "lengths") else cache.seq_len
            )
            k, v = cache.append(self.layer_idx, k, v)
        if self.cp_group is not None:
            if cache is not None or attn_bias is None:
                raise ValueError("context parallelism needs an explicit attn_bias and no KV cache")
            k = gather_sequence(k, self.cp_group)
            v = gather_sequence(v, self.cp_group)
        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        is_causal = attn_bias is None and t > 1
        needs_offset_mask = past_len > 0 and t > 1 and attn_bias is None
        if use_sdpa and attn_bias is None and not needs_offset_mask:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=is_causal and past_len == 0, scale=self.scale
            )
        elif use_sdpa and attn_bias is not None and attn_bias.dim() == 4 and attn_bias.shape[-1] == k.shape[-2]:
            # Additive mask through SDPA (memory-efficient kernels on GPU) instead
            # of materialising fp32 scores; rows are never fully masked (padding
            # queries see themselves, see dataloader.block_diagonal_mask).
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(q.dtype), scale=self.scale)
        else:
            bias = attn_bias
            if bias is not None and bias.dim() == 4 and bias.shape[-1] != k.shape[-2]:
                bias = bias[..., : k.shape[-2]]
            if needs_offset_mask:
                # Chunked prefill against an existing cache: queries are shifted
                # by `past_len`, so a boolean is_causal flag would be wrong.
                total = past_len + t
                causal = torch.ones(t, total, dtype=torch.bool, device=q.device).tril(diagonal=past_len)
                bias = torch.zeros(1, 1, t, total, device=q.device, dtype=torch.float32).masked_fill(
                    ~causal, float("-inf")
                )
            out = eager_attention(q, k, v, self.scale, attn_bias=bias, is_causal=is_causal and not needs_offset_mask)
        out = out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        return self.o_proj(out)

    def extra_repr(self) -> str:
        return (
            f"heads={self.num_heads}, kv_heads={self.num_kv_heads}, head_dim={self.head_dim}, "
            f"groups={self.num_groups}"
        )


def sdpa_backends() -> dict:
    """Report which SDPA backends this torch build can actually use."""
    info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: F401

        info["backends"] = [b.name for b in SDPBackend]
    except Exception:  # pragma: no cover
        info["backends"] = []
    if torch.cuda.is_available():
        info["flash_sdp"] = torch.backends.cuda.flash_sdp_enabled()
        info["mem_efficient_sdp"] = torch.backends.cuda.mem_efficient_sdp_enabled()
        info["math_sdp"] = torch.backends.cuda.math_sdp_enabled()
        info["device_name"] = torch.cuda.get_device_name(0)
    return info


__all__ = [
    "GroupedQueryAttention",
    "StaticKVCache",
    "PagedKVCache",
    "eager_attention",
    "sdpa_backends",
]
