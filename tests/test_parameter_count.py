"""Every parameter must be accounted for — three independent ways."""

from __future__ import annotations

import math

import pytest
import torch

from prometheus.eval.parameter_audit import (
    count_meta_model,
    independent_module_count,
    memory_projection,
    run_audit,
)
from prometheus.model.config import (
    SPEC_LITERAL,
    PrometheusConfig,
    RopeConfig,
    debug_config,
)


def test_shipped_config_is_60b_total(cfg_60b):
    total = cfg_60b.total_parameters()
    assert abs(total / 1e9 - 60.0) <= 0.5, f"total {total / 1e9:.3f}B outside 60.0 +/- 0.5B"


def test_shipped_config_is_3_5b_active(cfg_60b):
    active = cfg_60b.active_parameters()
    assert abs(active / 1e9 - 3.5) <= 0.2, f"active {active / 1e9:.3f}B outside 3.5 +/- 0.2B"


def test_three_counts_agree_at_60b_scale(cfg_60b):
    """Config formula == meta-device module tree == independent recount."""
    breakdown = cfg_60b.parameter_breakdown()["total"]
    assert independent_module_count(cfg_60b) == breakdown
    assert count_meta_model(cfg_60b) == breakdown


def test_spec_literal_is_80b_not_60b():
    """Pins the brief's arithmetic so the README can never silently drift."""
    assert SPEC_LITERAL.total_parameters() == 80_026_147_712, (
        f"expected 80.026B, got {SPEC_LITERAL.total_parameters() / 1e9:.4f}B"
    )
    assert abs(SPEC_LITERAL.active_parameters() / 1e9 - 9.324) < 0.005


def test_breakdown_sums_to_total(cfg_60b):
    b = cfg_60b.parameter_breakdown()
    parts = [v for k, v in b.items() if k != "total"]
    assert sum(parts) == b["total"]


def test_active_never_exceeds_total(cfg_60b):
    assert 0 < cfg_60b.active_parameters() < cfg_60b.total_parameters()


def test_routed_experts_dominate_total(cfg_60b):
    b = cfg_60b.parameter_breakdown()
    share = b["routed_experts_total"] / b["total"]
    assert 0.85 < share < 0.96, share


def test_active_ratio_matches_topk_over_experts(cfg_60b):
    """Active/total for the expert part must equal top_k/E exactly."""
    b = cfg_60b.parameter_breakdown()
    a = cfg_60b.active_parameter_breakdown()
    routed_total = b["routed_experts_total"]
    routed_active = a["routed_experts_topk"]
    assert routed_active == routed_total * cfg_60b.num_experts_per_tok // cfg_60b.num_routed_experts


@pytest.mark.parametrize(
    "hidden,experts,inter,layers",
    [(256, 4, 64, 2), (512, 8, 128, 4), (384, 6, 96, 3), (768, 12, 192, 12)],
)
def test_independent_count_matches_on_random_configs(hidden, experts, inter, layers):
    cfg = PrometheusConfig(
        vocab_size=2048,
        hidden_size=hidden,
        num_hidden_layers=layers,
        num_dense_layers=1,
        num_attention_heads=hidden // 64,
        num_key_value_heads=max(1, hidden // 256),
        head_dim=64,
        num_routed_experts=experts,
        num_shared_experts=2,
        num_experts_per_tok=min(2, experts),
        moe_intermediate_size=inter,
        dense_intermediate_size=inter * 2,
        max_position_embeddings=512,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=512),
    )
    assert independent_module_count(cfg) == cfg.total_parameters()


def test_live_module_tree_matches_debug_config():
    cfg = debug_config()
    model_total = count_meta_model(cfg)
    assert model_total == cfg.total_parameters()
    # ~155M target for the debug preset
    assert 120e6 < model_total < 200e6


def test_actual_instantiated_model_parameters():
    from prometheus.model.transformer import PrometheusForCausalLM

    cfg = debug_config()
    with torch.device("meta"):
        model = PrometheusForCausalLM(cfg)
    live = sum(p.numel() for p in model.parameters())
    assert live == cfg.total_parameters()
    # the audit helper on the module tree agrees too
    ids = model.parameter_audit()
    assert ids["total"] == live


def test_tied_embeddings_halve_the_head():
    cfg = debug_config().with_(tie_word_embeddings=True)
    untied = debug_config().total_parameters()
    assert cfg.total_parameters() == untied - cfg.vocab_size * cfg.hidden_size
    assert cfg.lm_head_parameters() == 0


def test_memory_projection_monotonic(cfg_60b):
    mem = memory_projection(cfg_60b)
    assert mem["fp32"] > mem["bf16"] > mem["q8_0"] > mem["q4_0"] > mem["q3_k_m"] > 0
    # sanity: 4-bit weights of a 60B model land in the 30 GiB class
    assert 28 < mem["q4_0"] < 36


def test_kv_cache_budget_matches_hand_calc(cfg_60b):
    # 48 layers * 2 (K,V) * 8 kv heads * 128 head_dim * 262144 tokens * 1 byte
    expected = 48 * 2 * 8 * 128 * 262_144 / 1024**3
    assert math.isclose(cfg_60b.kv_cache_bytes(1, 262_144, kv_bits=8.0) / 1024**3, expected, rel_tol=1e-9)


def test_config_rejects_bad_shapes():
    with pytest.raises(ValueError):
        PrometheusConfig(hidden_size=4096, num_attention_heads=32, head_dim=64)
    with pytest.raises(ValueError):
        PrometheusConfig(num_experts_per_tok=999)
    with pytest.raises(ValueError):
        PrometheusConfig(num_dense_layers=48)
    with pytest.raises(ValueError):
        PrometheusConfig(gate_fn="softmaxx")


def test_yaml_roundtrip(tmp_path, cfg_60b):
    path = tmp_path / "cfg.yaml"
    cfg_60b.to_yaml(path)
    again = PrometheusConfig.from_yaml(path)
    assert again == cfg_60b
    assert again.total_parameters() == cfg_60b.total_parameters()


def test_audit_cli_reports_targets(cfg_60b):
    res = run_audit(cfg_60b, name="test", live=False, expect_total_b=60.0, expect_active_b=3.5)
    assert res.total == cfg_60b.total_parameters()
    assert res.independent_total == res.total
