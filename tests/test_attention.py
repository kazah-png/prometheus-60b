"""Attention: GQA shapes, causal masking, KV-cache and paged-cache parity."""

from __future__ import annotations

import torch

from prometheus.model.attention import (
    GroupedQueryAttention,
    PagedKVCache,
    StaticKVCache,
    eager_attention,
    sdpa_backends,
)
from prometheus.model.config import debug_config
from prometheus.model.rope import RotaryEmbedding


def test_gqa_projection_shapes():
    cfg = debug_config()
    attn = GroupedQueryAttention(cfg)
    x = torch.randn(2, 5, cfg.hidden_size)
    rope = RotaryEmbedding(cfg)
    cos, sin = rope(torch.arange(5).unsqueeze(0))
    out = attn(x, cos, sin)
    assert out.shape == x.shape
    n = sum(p.numel() for p in attn.parameters())
    assert n == cfg.attention_parameters()


def test_group_query_ratio():
    cfg = debug_config()
    attn = GroupedQueryAttention(cfg)
    assert attn.num_groups == cfg.num_attention_heads // cfg.num_key_value_heads


def test_future_tokens_do_not_change_the_past():
    torch.manual_seed(0)
    cfg = debug_config()
    attn = GroupedQueryAttention(cfg).eval()
    rope = RotaryEmbedding(cfg)
    x = torch.randn(1, 6, cfg.hidden_size)
    cos, sin = rope(torch.arange(6).unsqueeze(0))
    with torch.no_grad():
        full = attn(x, cos, sin)
        prefix = attn(x[:, :3], cos[:, :, :3], sin[:, :, :3])
    assert torch.allclose(full[:, :3], prefix, atol=1e-5)


def test_eager_matches_sdpa():
    torch.manual_seed(0)
    cfg = debug_config()
    attn = GroupedQueryAttention(cfg).eval()
    rope = RotaryEmbedding(cfg)
    x = torch.randn(2, 7, cfg.hidden_size)
    cos, sin = rope(torch.arange(7).unsqueeze(0))
    with torch.no_grad():
        a = attn(x, cos, sin, use_sdpa=True)
        b = attn(x, cos, sin, use_sdpa=False)
    assert torch.allclose(a, b, atol=1e-5)


def test_eager_attention_softmax_rows_sum_to_one():
    q = torch.randn(1, 2, 4, 8)
    k = torch.randn(1, 2, 6, 8)
    v = torch.randn(1, 2, 6, 8)
    out = eager_attention(q, k, v, scale=0.1)
    assert out.shape == q.shape
    # brute force
    scores = (q @ k.transpose(-1, -2)) * 0.1
    expected = torch.softmax(scores, -1) @ v
    assert torch.allclose(out, expected, atol=1e-6)


def test_static_cache_chunked_prefill_matches_full_forward():
    cfg = debug_config()
    model_attn = GroupedQueryAttention(cfg).eval()
    rope = RotaryEmbedding(cfg)
    x = torch.randn(1, 12, cfg.hidden_size)
    cos, sin = rope(torch.arange(12).unsqueeze(0))
    with torch.no_grad():
        ref = model_attn(x, cos, sin)
        cache = StaticKVCache(cfg, 1, 32)
        first = model_attn(x[:, :7], cos[:, :, :7], sin[:, :, :7], cache=cache)
        second = model_attn(x[:, 7:], cos[:, :, 7:], sin[:, :, 7:], cache=cache)
    assert torch.allclose(first, ref[:, :7], atol=1e-5)
    assert torch.allclose(second, ref[:, 7:], atol=1e-5)


def test_paged_cache_matches_static_cache():
    cfg = debug_config()
    attn = GroupedQueryAttention(cfg).eval()
    rope = RotaryEmbedding(cfg)
    x = torch.randn(2, 9, cfg.hidden_size)
    cos, sin = rope(torch.arange(9).unsqueeze(0))
    with torch.no_grad():
        static = StaticKVCache(cfg, 2, 32)
        paged = PagedKVCache(cfg, 2, 32, page_size=4)
        a = attn(x, cos, sin, cache=static)
        b = attn(x, cos, sin, cache=paged)
    assert torch.allclose(a, b, atol=1e-5)


def test_paged_cache_allocates_only_pages_in_use():
    cfg = debug_config()
    cache = PagedKVCache(cfg, 1, 64, page_size=8)
    assert cache.gather(0)[0].shape[-2] == 0
    k = torch.randn(1, cfg.num_key_value_heads, 10, cfg.head_dim)
    cache.append(0, k, k)
    assert cache.seq_len == 10
    kk, vv = cache.gather(0)
    assert kk.shape == (1, cfg.num_key_value_heads, 10, cfg.head_dim)
    assert torch.allclose(kk, k)


def test_cache_overflow_is_loud():
    cfg = debug_config()
    cache = StaticKVCache(cfg, 1, 4)
    k = torch.randn(1, cfg.num_key_value_heads, 3, cfg.head_dim)
    cache.append(0, k, k)
    try:
        cache.append(0, k, k)
    except RuntimeError as exc:
        assert "overflow" in str(exc)
    else:
        raise AssertionError("expected overflow error")


def test_batch_elements_are_independent():
    torch.manual_seed(0)
    cfg = debug_config()
    attn = GroupedQueryAttention(cfg).eval()
    rope = RotaryEmbedding(cfg)
    x = torch.randn(3, 5, cfg.hidden_size)
    cos, sin = rope(torch.arange(5).unsqueeze(0))
    with torch.no_grad():
        batched = attn(x, cos, sin)
        single = attn(x[1:2], cos, sin)
    assert torch.allclose(batched[1:2], single, atol=1e-6)


def test_sdpa_backend_reporting():
    info = sdpa_backends()
    assert "torch" in info
    assert isinstance(info["cuda"], bool)
