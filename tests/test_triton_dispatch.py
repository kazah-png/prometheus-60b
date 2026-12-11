"""Grouped-GEMM scheduling is tested even where Triton cannot run.

The tile map and the torch tiling are the *contract* the Triton kernel
implements; if they are right, a GPU host only has to trust the same index
arithmetic.
"""

from __future__ import annotations

import pytest
import torch

from prometheus.kernels.triton_moe_dispatch import (
    TRITON_AVAILABLE,
    bucket_tokens,
    build_tile_map,
    expert_offsets_from_counts,
    grouped_expert_forward,
    grouped_gemm,
    grouped_gemm_torch,
    kernel_status,
)
from prometheus.model.moe import MoEGate, StackedExperts


def test_offsets_are_inclusive_prefix_sums():
    counts = torch.tensor([3, 0, 2, 5])
    off = expert_offsets_from_counts(counts)
    assert off.tolist() == [0, 3, 3, 5, 10]


def test_tile_map_covers_every_tile_exactly_once():
    counts = torch.tensor([5, 0, 7, 3])
    off = expert_offsets_from_counts(counts)
    block_m, block_n, n = 4, 8, 20
    tiles = build_tile_map(off, n, block_m, block_n)
    expected = 0
    for c in counts.tolist():
        if c:
            expected += ((c + block_m - 1) // block_m) * ((n + block_n - 1) // block_n)
    assert tiles.shape == (expected, 3)
    seen = set()
    for e, m, nn in tiles.tolist():
        assert (e, m, nn) not in seen
        seen.add((e, m, nn))
        count = int(counts[e])
        assert m * block_m < count
        assert nn * block_n < n


def test_grouped_gemm_matches_per_expert_matmul():
    torch.manual_seed(0)
    e, k, n = 5, 12, 17
    counts = torch.tensor([3, 0, 4, 1, 2])
    off = expert_offsets_from_counts(counts)
    a = torch.randn(int(counts.sum()), k)
    b = torch.randn(e, k, n)
    out = grouped_gemm_torch(a, b, off, block_m=2, block_n=4)
    ref = torch.zeros_like(out)
    for expert in range(e):
        s, t = int(off[expert]), int(off[expert + 1])
        if t > s:
            ref[s:t] = a[s:t] @ b[expert]
    assert torch.allclose(out, ref, atol=1e-5)


def test_grouped_gemm_odd_block_sizes():
    torch.manual_seed(1)
    counts = torch.tensor([1, 7])
    off = expert_offsets_from_counts(counts)
    a = torch.randn(8, 5)
    b = torch.randn(2, 5, 3)
    out = grouped_gemm_torch(a, b, off, block_m=3, block_n=2)
    ref = torch.cat([a[0:1] @ b[0], a[1:8] @ b[1]])
    assert torch.allclose(out, ref, atol=1e-5)


def test_bucket_tokens_roundtrip():
    x = torch.randn(6, 4)
    idx = torch.tensor([[0, 1], [2, 2], [1, 3], [0, 3], [2, 0], [1, 1]])
    w = torch.rand(6, 2)
    xs, order, off, gates = bucket_tokens(x, idx, w, num_experts=4)
    assert xs.shape[0] == 12
    # offsets are non-decreasing and end at 12
    assert off[-1].item() == 12
    # reconstruct: sorted position j -> original token order[j] // k, gate w[token, order[j] % k]
    k = idx.shape[1]
    for j in range(12):
        slot = int(order[j])
        tok, which = divmod(slot, k)
        assert torch.allclose(xs[j], x[tok])
        assert torch.allclose(gates[j], w[tok, which])


def test_grouped_expert_forward_matches_bucketed_path(tiny_moe_cfg):
    torch.manual_seed(0)
    experts = StackedExperts(tiny_moe_cfg)
    gate = MoEGate(tiny_moe_cfg)
    x = torch.randn(13, tiny_moe_cfg.hidden_size)
    r = gate(x)
    with torch.no_grad():
        experts.impl = "auto"
        ref = experts(x, r.topk_indices, r.topk_weights)
        fast = grouped_expert_forward(x, r.topk_indices, r.topk_weights, experts, block_m=4, block_n=8)
    assert torch.allclose(ref, fast, atol=2e-5)


def test_grouped_expert_forward_refuses_autograd():
    cfg = None
    from prometheus.model.config import RopeConfig, PrometheusConfig

    cfg = PrometheusConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_dense_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=32,
        num_routed_experts=4,
        num_shared_experts=0,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        dense_intermediate_size=32,
        max_position_embeddings=64,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=64),
    )
    experts = StackedExperts(cfg)
    x = torch.randn(3, cfg.hidden_size, requires_grad=True)
    idx = torch.tensor([[0, 1], [1, 2], [2, 3]])
    w = torch.full((3, 2), 0.5)
    with pytest.raises(RuntimeError, match="inference fast path"):
        grouped_expert_forward(x, idx, w, experts)


def test_grouped_gemm_dispatch_falls_back_without_cuda():
    counts = torch.tensor([2, 2])
    off = expert_offsets_from_counts(counts)
    a = torch.randn(4, 6)
    b = torch.randn(2, 6, 5)
    out = grouped_gemm(a, b, off)
    ref = torch.cat([a[:2] @ b[0], a[2:] @ b[1]])
    assert torch.allclose(out, ref, atol=1e-5)


def test_kernel_status_is_honest():
    status = kernel_status()
    assert status["triton_available"] == TRITON_AVAILABLE
    assert isinstance(status["triton_version"], (str, type(None)))
    if not torch.cuda.is_available():
        assert status["cuda_available"] is False
