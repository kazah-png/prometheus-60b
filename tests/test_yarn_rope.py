"""YaRN RoPE: frequency schedule, relative-position invariance, 262k behaviour."""

from __future__ import annotations

import math

import pytest
import torch

from prometheus.model.config import PrometheusConfig, RopeConfig
from prometheus.model.rope import (
    RotaryEmbedding,
    apply_rotary_pos_emb,
    build_inv_freq,
    default_inv_freq,
    rope_reference,
    rotate_half,
    yarn_inv_freq,
)


def test_rotate_half_is_orthogonal():
    x = torch.randn(4, 5, 8)
    r = rotate_half(x)
    assert torch.allclose(x.pow(2).sum(-1), r.pow(2).sum(-1), atol=1e-6)


def test_rope_preserves_norm():
    torch.manual_seed(0)
    cfg = PrometheusConfig()
    x = torch.randn(3, 4, 10, cfg.head_dim)
    rope = RotaryEmbedding(cfg)
    pos = torch.arange(10).unsqueeze(0)
    cos, sin = rope(pos)
    q, k = x[:, :2], x[:, 2:]
    qr, kr = apply_rotary_pos_emb(q, k, cos, sin)
    # YaRN scales cos/sin by mscale = 0.1*ln(factor)+1, so the rotated vectors
    # are exactly mscale * the originals in norm (rotation itself is lossless).
    mscale = cfg.rope.resolved_attention_factor()
    assert torch.allclose(qr.norm(dim=-1), q.norm(dim=-1) * mscale, atol=2e-3)
    assert torch.allclose(kr.norm(dim=-1), k.norm(dim=-1) * mscale, atol=2e-3)


def test_rope_matches_complex_reference():
    torch.manual_seed(0)
    inv = default_inv_freq(RopeConfig(theta=10_000.0, scaling="none"), 64)
    x = torch.randn(6, 64)
    pos = torch.arange(6)
    ref = rope_reference(x, pos, inv)
    cos = torch.cos(torch.outer(pos.float(), inv))
    cos = torch.cat([cos, cos], -1)
    sin = torch.sin(torch.outer(pos.float(), inv))
    sin = torch.cat([sin, sin], -1)
    out = x.float() * cos + rotate_half(x.float()) * sin
    assert torch.allclose(out, ref, atol=1e-5)


def test_relative_position_invariance():
    """<R(p)q, R(p+d)k> must not depend on p (the defining RoPE property)."""
    torch.manual_seed(0)
    cfg = PrometheusConfig()
    rope = RotaryEmbedding(cfg)
    q = torch.randn(1, 1, 1, cfg.head_dim)
    k = torch.randn(1, 1, 1, cfg.head_dim)
    delta = 37
    logits = []
    for p in (0, 1, 500, 5000, 200_000):
        cos_q, sin_q = rope(torch.tensor([[p]]))
        cos_k, sin_k = rope(torch.tensor([[p + delta]]))
        qr, _ = apply_rotary_pos_emb(q, q.clone(), cos_q, sin_q)
        _, kr = apply_rotary_pos_emb(k.clone(), k, cos_k, sin_k)
        logits.append(float((qr * kr).sum()))
    spread = max(logits) - min(logits)
    scale = max(abs(min(logits)), abs(max(logits)), 1e-6)
    assert spread / scale < 5e-3, (spread, logits)


def test_yarn_keeps_high_frequencies_and_interpolates_low_ones():
    rope = RopeConfig(theta=1_000_000.0, scaling="yarn", factor=8.0, original_max_position_embeddings=32768)
    dim = 128
    yarn = yarn_inv_freq(rope, dim)
    default = default_inv_freq(RopeConfig(theta=rope.theta, scaling="none"), dim)
    assert torch.allclose(yarn[:2], default[:2], rtol=1e-4)
    assert torch.allclose(yarn[-2:], default[-2:] / 8.0, rtol=1e-3)
    assert torch.all(yarn > 0)
    assert torch.all(yarn[1:] < yarn[:-1])


def test_yarn_extension_reaches_262k_stably():
    cfg = PrometheusConfig()
    rope = RotaryEmbedding(cfg, cache=False)
    pos = torch.tensor([[262_143]])
    cos, sin = rope(pos)
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()
    mscale = cfg.rope.resolved_attention_factor()
    assert torch.allclose(cos.pow(2) + sin.pow(2), torch.full_like(cos, mscale**2), atol=1e-3)


def test_yarn_attention_temperature_is_applied():
    cfg = PrometheusConfig()
    mscale = cfg.rope.resolved_attention_factor()
    assert math.isclose(mscale, 0.1 * math.log(8.0) + 1.0, rel_tol=1e-9)
    rope = RotaryEmbedding(cfg)
    cos, sin = rope(torch.arange(4).unsqueeze(0))
    assert cos.abs().max() <= mscale + 1e-5


def test_linear_scaling_is_one_over_factor():
    rope = RopeConfig(theta=10_000.0, scaling="linear", factor=4.0, original_max_position_embeddings=8192)
    inv = build_inv_freq(rope, 64)
    assert torch.allclose(inv, default_inv_freq(RopeConfig(theta=10_000.0, scaling="none"), 64) / 4.0)


def test_positions_are_not_cached_beyond_request():
    cfg = PrometheusConfig()
    rope = RotaryEmbedding(cfg, cache=True)
    cos, sin = rope(torch.arange(8).unsqueeze(0))
    assert cos.shape == (1, 1, 8, cfg.head_dim)
    assert rope._cached_len == 8
    cos2, _ = rope(torch.arange(4).unsqueeze(0))
    assert cos2.shape[-2] == 4
    assert torch.allclose(cos2[0, 0], cos[0, 0, :4])


def test_non_contiguous_positions_use_general_path():
    cfg = PrometheusConfig()
    rope = RotaryEmbedding(cfg)
    cos, _ = rope(torch.tensor([[3, 1, 4]]))
    cos_ref, _ = rope(torch.tensor([[0, 1, 2]]))
    assert not torch.allclose(cos[0, 0, 0], cos_ref[0, 0, 0])
    assert torch.allclose(cos[0, 0, 1], cos_ref[0, 0, 1])


def test_yarn_beta_parameters_change_the_ramp():
    a = yarn_inv_freq(RopeConfig(factor=8.0, beta_fast=32.0, beta_slow=1.0), 128)
    b = yarn_inv_freq(RopeConfig(factor=8.0, beta_fast=16.0, beta_slow=2.0), 128)
    assert not torch.allclose(a, b)


@pytest.mark.parametrize("factor", [2.0, 4.0, 8.0, 16.0])
def test_scaling_factor_monotonicity(factor):
    inv = yarn_inv_freq(RopeConfig(factor=factor, original_max_position_embeddings=32768), 128)
    assert torch.all(inv[1:] <= inv[:-1] + 1e-9)
    assert inv[-1] < 1.0 / (factor * 1e3)
