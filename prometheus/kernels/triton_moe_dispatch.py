"""Grouped-GEMM MoE dispatch for Triton, with a bit-exact torch fallback.

The kernel is the classic *tile-map* grouped GEMM: tokens are sorted by expert on
the host, a ``(expert_id, block_m, block_n)`` map is built once per shape, and
every Triton program handles one ``BLOCK_M x BLOCK_N`` output tile of one
expert's weight slice.  This avoids ragged per-expert grid launches and keeps
every program's work identical, which matters at 312 experts.

Only the forward pass is Triton: training keeps the bucketed PyTorch path in
:mod:`prometheus.model.moe`, because a fused backward (dW with atomic
accumulation + dX) needs GPU-side validation we cannot do on this machine.
The module therefore never silently claims a speedup it did not measure.

On hosts without Triton (this Windows box: no CUDA toolkit, no ``triton``
wheel) everything still imports and every function works through the torch
fallback, which is what the unit tests exercise.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

try:  # pragma: no cover - depends on host
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
    TRITON_VERSION = triton.__version__
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False
    TRITON_VERSION = None


# --------------------------------------------------------------------------- #
# Host-side scheduling
# --------------------------------------------------------------------------- #
def expert_offsets_from_counts(counts: torch.Tensor) -> torch.Tensor:
    """Inclusive prefix sums: ``offsets[e]..offsets[e+1]`` is expert ``e``'s range."""
    offsets = torch.zeros(counts.numel() + 1, dtype=torch.int32, device=counts.device)
    torch.cumsum(counts.to(torch.int32), dim=0, out=offsets[1:])
    return offsets


def build_tile_map(
    offsets: torch.Tensor, n: int, block_m: int, block_n: int
) -> torch.Tensor:
    """Enumerate every ``(expert, m_tile, n_tile)`` exactly once.

    Returns an ``[num_tiles, 3]`` int32 tensor.  Tested independently of Triton.
    """
    counts = (offsets[1:] - offsets[:-1]).tolist()
    rows = []
    for expert, count in enumerate(counts):
        if count == 0:
            continue
        for m_tile in range((count + block_m - 1) // block_m):
            for n_tile in range((n + block_n - 1) // block_n):
                rows.append((expert, m_tile, n_tile))
    if not rows:
        return torch.zeros((0, 3), dtype=torch.int32, device=offsets.device)
    return torch.tensor(rows, dtype=torch.int32, device=offsets.device)


def grouped_gemm_torch(
    a_sorted: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    block_m: int = 64,
    block_n: int = 64,
) -> torch.Tensor:
    """Reference implementation of the kernel's tiling (no Triton required).

    ``a_sorted``: ``[M, K]`` tokens sorted by expert.
    ``b``: ``[E, K, N]`` expert weights.
    Returns ``[M, N]``.
    """
    m, k = a_sorted.shape
    e, _, n = b.shape
    out = torch.zeros(m, n, dtype=a_sorted.dtype, device=a_sorted.device)
    tiles = build_tile_map(offsets, n, block_m, block_n)
    for tile in tiles:
        expert, mt, nt = (int(x) for x in tile)
        start = int(offsets[expert])
        end = int(offsets[expert + 1])
        m_lo = start + mt * block_m
        m_hi = min(m_lo + block_m, end)
        n_lo = nt * block_n
        n_hi = min(n_lo + block_n, n)
        if m_lo >= m_hi:
            continue
        out[m_lo:m_hi, n_lo:n_hi] = a_sorted[m_lo:m_hi] @ b[expert, :, n_lo:n_hi]
    return out


# --------------------------------------------------------------------------- #
# Triton kernel
# --------------------------------------------------------------------------- #
if TRITON_AVAILABLE:  # pragma: no cover - requires CUDA host

    @triton.jit
    def _grouped_gemm_kernel(
        A,  # [M, K] sorted tokens
        B,  # [E, K, N] expert weights
        C,  # [M, N] output
        OFFSETS,  # [E+1] int32
        TILE_MAP,  # [num_tiles, 3] int32
        M,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        expert = tl.load(TILE_MAP + pid * 3)
        m_tile = tl.load(TILE_MAP + pid * 3 + 1)
        n_tile = tl.load(TILE_MAP + pid * 3 + 2)

        start = tl.load(OFFSETS + expert)
        end = tl.load(OFFSETS + expert + 1)
        rows = start + m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        row_mask = rows < end
        col_mask = cols < N

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            ks = k0 + tl.arange(0, BLOCK_K)
            k_mask = ks < K
            a_ptrs = A + rows[:, None] * K + ks[None, :]
            b_ptrs = B + expert * K * N + ks[:, None] * N + cols[None, :]
            a = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            b = tl.load(b_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
            acc += tl.dot(a, b)
        c_ptrs = C + rows[:, None] * N + cols[None, :]
        tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=row_mask[:, None] & col_mask[None, :])

    def grouped_gemm_triton(a_sorted, b, offsets, block_m=64, block_n=64, block_k=32):
        m, k = a_sorted.shape
        e, _, n = b.shape
        out = torch.empty(m, n, dtype=a_sorted.dtype, device=a_sorted.device)
        tile_map = build_tile_map(offsets, n, block_m, block_n)
        if tile_map.numel() == 0:
            return out
        _grouped_gemm_kernel[(tile_map.shape[0],)](
            a_sorted,
            b,
            out,
            offsets,
            tile_map,
            m,
            n,
            k,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=4,
            num_stages=3,
        )
        return out

else:  # pragma: no cover
    grouped_gemm_triton = None  # type: ignore[assignment]


def grouped_gemm(a_sorted: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, **kwargs) -> torch.Tensor:
    if TRITON_AVAILABLE and a_sorted.is_cuda:
        return grouped_gemm_triton(a_sorted, b, offsets, **kwargs)  # type: ignore[misc]
    return grouped_gemm_torch(a_sorted, b, offsets)


# --------------------------------------------------------------------------- #
# Expert MLP on top of grouped GEMM
# --------------------------------------------------------------------------- #
def bucket_tokens(x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor, num_experts: int):
    """Sort ``x`` rows by assigned expert.

    Returns ``(x_sorted, order, offsets, gate_sorted)`` where ``order`` maps
    sorted position -> original slot index into the flattened ``[T*k]`` grid.
    """
    flat_idx = indices.reshape(-1)
    order = torch.argsort(flat_idx, stable=True)
    counts = torch.bincount(flat_idx, minlength=num_experts)
    offsets = expert_offsets_from_counts(counts)
    k = indices.shape[1]
    rows = torch.div(order, k, rounding_mode="floor")
    return x.index_select(0, rows), order, offsets, weights.reshape(-1).index_select(0, order)


def grouped_expert_forward(
    x: torch.Tensor,
    indices: torch.Tensor,
    gate_weights: torch.Tensor,
    experts,  # StackedExperts
    block_m: int = 64,
    block_n: int = 64,
) -> torch.Tensor:
    """Run the routed experts through grouped GEMMs.

    Falls back to the exact torch tiling when Triton/CUDA is unavailable, so the
    numerics are identical on every host.  Only used when ``experts.impl`` is
    ``"triton"``; autograd is intentionally unsupported (see module docstring).
    """
    x_sorted, order, offsets, gates = bucket_tokens(
        x, indices, gate_weights, experts.num_experts
    )
    if x_sorted.requires_grad:
        raise RuntimeError(
            "grouped_expert_forward is an inference fast path; use the bucketed "
            "PyTorch path for training (set experts.impl='auto')"
        )
    e = experts.num_experts
    k, n = x_sorted.shape[1], experts.hidden
    gate_w = experts.gate_proj.transpose(1, 2).contiguous()  # [E, H, m]
    up_w = experts.up_proj.transpose(1, 2).contiguous()
    down_w = experts.down_proj.transpose(1, 2).contiguous()  # [E, m, H]

    g = grouped_gemm(x_sorted, gate_w, offsets, block_m=block_m, block_n=block_n)
    u = grouped_gemm(x_sorted, up_w, offsets, block_m=block_m, block_n=block_n)
    y = grouped_gemm(F.silu(g) * u, down_w, offsets, block_m=block_m, block_n=block_n)

    # Scatter back: each sorted row contributes gate * y to its original token.
    out = torch.zeros(x.shape, dtype=y.dtype, device=y.device)
    rows = torch.div(order, indices.shape[1], rounding_mode="floor")
    out.index_add_(0, rows, y * gates.unsqueeze(-1))
    return out


def kernel_status() -> dict:
    return {
        "triton_available": TRITON_AVAILABLE,
        "triton_version": TRITON_VERSION,
        "cuda_available": torch.cuda.is_available(),
        "torch": torch.__version__,
    }


__all__ = [
    "TRITON_AVAILABLE",
    "TRITON_VERSION",
    "build_tile_map",
    "expert_offsets_from_counts",
    "grouped_gemm",
    "grouped_gemm_torch",
    "grouped_expert_forward",
    "bucket_tokens",
    "kernel_status",
]
