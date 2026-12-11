"""Rotary position embeddings with YaRN context extension to 262 144 tokens.

Two things are implemented here and both are tested:

1. ``yarn_inv_freq`` — the NTK-aware YaRN frequency schedule from
   Peng et al. 2023 ("YaRN: Efficient Context Window Extension of Large
   Language Models").  High-frequency dimensions keep their original rotation
   (so local syntax is untouched), low-frequency dimensions are linearly
   interpolated by ``1/factor``, and the transition is a linear ramp over the
   dimensions whose wavelength falls between ``beta_fast`` and ``beta_slow``
   rotations of the training window.
2. ``RotaryEmbedding`` — a cache-aware module that materialises cos/sin for the
   *actual* position ids of a batch (never a full 262k table), and applies the
   YaRN temperature correction (``mscale``) to those tables.

The relative-position property (``<R(p)q, R(p+d)k>`` independent of ``p``) is
asserted numerically in ``tests/test_yarn_rope.py``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from .config import PrometheusConfig, RopeConfig


# --------------------------------------------------------------------------- #
# Frequency schedules
# --------------------------------------------------------------------------- #
def _correction_dim(num_rotations: float, dim: int, base: float, max_position: int) -> float:
    """Dimension index whose wavelength is ``max_position / num_rotations``."""
    return (dim * math.log(max_position / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(base))


def _correction_range(
    dim: int,
    base: float,
    max_position: int,
    beta_fast: float,
    beta_slow: float,
    truncate: bool,
) -> Tuple[float, float]:
    low = _correction_dim(beta_fast, dim, base, max_position)
    high = _correction_dim(beta_slow, dim, base, max_position)
    if truncate:
        low = math.floor(low)
        high = math.ceil(high)
    return max(low, 0.0), min(high, dim - 1.0)


def _linear_ramp(low: float, high: float, dim: int) -> torch.Tensor:
    if low == high:
        high = low + 0.001
    ramp = (torch.arange(dim, dtype=torch.float32) - low) / (high - low)
    return ramp.clamp(0.0, 1.0)


def yarn_inv_freq(rope: RopeConfig, dim: int) -> torch.Tensor:
    """YaRN inverse frequencies, shape ``[dim // 2]``."""
    base = rope.theta
    pos_freqs = base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (rope.factor * pos_freqs)
    low, high = _correction_range(
        dim, base, rope.original_max_position_embeddings, rope.beta_fast, rope.beta_slow, rope.truncate
    )
    # ``ramp`` goes 0 -> 1 as the dimension wavelength grows.  High-frequency
    # dimensions (ramp = 0) keep the extrapolated schedule; low-frequency ones
    # (ramp = 1) are fully interpolated by 1/factor.
    ramp = _linear_ramp(low, high, dim // 2)
    inv_freq = (1.0 - ramp) * inv_freq_extrapolation + ramp * inv_freq_interpolation
    return inv_freq


def linear_inv_freq(rope: RopeConfig, dim: int) -> torch.Tensor:
    pos_freqs = rope.theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    return 1.0 / (rope.factor * pos_freqs)


def default_inv_freq(rope: RopeConfig, dim: int) -> torch.Tensor:
    return 1.0 / (rope.theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))


def build_inv_freq(rope: RopeConfig, dim: int) -> torch.Tensor:
    if rope.scaling == "yarn":
        return yarn_inv_freq(rope, dim)
    if rope.scaling == "linear":
        return linear_inv_freq(rope, dim)
    return default_inv_freq(rope, dim)


# --------------------------------------------------------------------------- #
# Rotation primitives
# --------------------------------------------------------------------------- #
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """``[x1, x2] -> [-x2, x1]`` over the last dimension."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to ``q``/``k`` of shape ``[B, H, T, D]``.

    ``cos``/``sin`` must broadcast to ``[B, 1, T, D]`` (they hold the duplicated
    half-rotation layout).
    """
    q_out = (q.float() * cos + rotate_half(q.float()) * sin).to(q.dtype)
    k_out = (k.float() * cos + rotate_half(k.float()) * sin).to(k.dtype)
    return q_out, k_out


def rope_reference(x: torch.Tensor, positions: torch.Tensor, inv_freq: torch.Tensor, mscale: float = 1.0) -> torch.Tensor:
    """Slow, obviously-correct complex-exponential RoPE used by the tests.

    ``x``: ``[T, D]``; ``positions``: ``[T]``.
    """
    half = x.shape[-1] // 2
    angles = torch.outer(positions.float(), inv_freq.float())  # [T, D/2]
    cos, sin = torch.cos(angles), torch.sin(angles)
    x1, x2 = x.float()[..., :half], x.float()[..., half:]
    # Rotation written in the (cos, sin) subtraction form, i.e. an independent
    # code path from ``apply_rotary_pos_emb``'s (x*cos + rot_half(x)*sin).
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return (torch.cat([out1, out2], dim=-1) * mscale).to(x.dtype)


# --------------------------------------------------------------------------- #
# Module
# --------------------------------------------------------------------------- #
class RotaryEmbedding(nn.Module):
    """Position-embedding producer with a bounded, dtype-aware cache.

    The cache stores ``cos``/``sin`` for at most ``max_cached_tokens`` positions
    (default 262 144).  Memory at f32 with ``head_dim=128`` is
    ``262144 * 128 * 4 * 2 = 256 MiB`` — deliberately *not* materialised at
    import time; it grows on demand and can be disabled on tight hosts with
    ``cache=False``.
    """

    def __init__(self, cfg: PrometheusConfig, cache: bool = True) -> None:
        super().__init__()
        self.head_dim = cfg.head_dim
        self.max_position_embeddings = cfg.max_position_embeddings
        self.rope = cfg.rope
        self.cache_enabled = cache
        self.attention_factor = cfg.rope.resolved_attention_factor()
        inv_freq = build_inv_freq(cfg.rope, cfg.head_dim)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None
        self._cached_len = 0
        self._cached_device: Optional[torch.device] = None
        self._cached_dtype: Optional[torch.dtype] = None

    # -- table construction ------------------------------------------------
    def _build(self, seq_len: int, device: torch.device, dtype: torch.dtype, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device).float())  # [T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # duplicated halves
        scale = self.attention_factor if self.rope.scaling == "yarn" else 1.0
        cos = emb.cos() * scale
        sin = emb.sin() * scale
        return cos.to(dtype), sin.to(dtype)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cos/sin as ``[B, 1, T, D]`` for the given ``position_ids``.

        ``position_ids``: ``[B, T]`` (int64).
        """
        if position_ids.dim() == 1:
            position_ids = position_ids.unsqueeze(0)
        b, t = position_ids.shape
        device = position_ids.device
        contiguous = bool(torch.all(position_ids[0] == torch.arange(t, device=device)))
        if self.cache_enabled and contiguous and dtype == torch.float32:
            if (
                self._cos is None
                or self._cached_len < t
                or self._cached_device != device
                or self._cached_dtype != dtype
            ):
                self._cos, self._sin = self._build(t, device, dtype)
                self._cached_len, self._cached_device, self._cached_dtype = t, device, dtype
            cos, sin = self._cos[:t], self._sin[:t]
            return cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
        # General path: arbitrary (possibly non-contiguous / batched) positions.
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq.to(device).float().unsqueeze(0).unsqueeze(0)
        emb = torch.cat((freqs, freqs), dim=-1)
        scale = self.attention_factor if self.rope.scaling == "yarn" else 1.0
        cos = (emb.cos() * scale).to(dtype).unsqueeze(1)
        sin = (emb.sin() * scale).to(dtype).unsqueeze(1)
        return cos, sin

    def extra_repr(self) -> str:
        return (
            f"head_dim={self.head_dim}, theta={self.rope.theta}, scaling={self.rope.scaling}, "
            f"factor={self.rope.factor}, mscale={self.attention_factor:.4f}"
        )


def build_rope(cfg: PrometheusConfig, cache: bool = True) -> RotaryEmbedding:
    return RotaryEmbedding(cfg, cache=cache)


__all__ = [
    "RotaryEmbedding",
    "apply_rotary_pos_emb",
    "rotate_half",
    "rope_reference",
    "yarn_inv_freq",
    "linear_inv_freq",
    "build_inv_freq",
    "build_rope",
]
