"""Router correctness: top-k semantics, aux-loss-free balancing, dispatch parity."""

from __future__ import annotations

import pytest
import torch

from prometheus.model.config import PrometheusConfig, RopeConfig
from prometheus.model.moe import MoEBlock, MoEGate, SharedExperts, StackedExperts


def make_cfg(**overrides) -> PrometheusConfig:
    base = dict(
        vocab_size=1024,
        hidden_size=64,
        num_hidden_layers=2,
        num_dense_layers=0,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=64,
        num_routed_experts=16,
        num_shared_experts=2,
        num_experts_per_tok=4,
        moe_intermediate_size=32,
        dense_intermediate_size=128,
        max_position_embeddings=256,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=256),
    )
    base.update(overrides)
    return PrometheusConfig(**base)


def test_gate_shapes_and_normalisation():
    cfg = make_cfg()
    gate = MoEGate(cfg)
    x = torch.randn(7, cfg.hidden_size)
    out = gate(x)
    assert out.topk_indices.shape == (7, cfg.num_experts_per_tok)
    assert out.topk_weights.shape == (7, cfg.num_experts_per_tok)
    # Normalised top-k gates are scaled by route_scale.
    assert torch.allclose(
        out.topk_weights.sum(-1), torch.full((7,), cfg.route_scale), atol=1e-5
    )
    assert out.counts.sum().item() == 7 * cfg.num_experts_per_tok
    assert out.counts.shape == (cfg.num_routed_experts,)


def test_gate_weights_come_from_unshifted_scores():
    cfg = make_cfg()
    gate = MoEGate(cfg)
    x = torch.randn(5, cfg.hidden_size)
    base = gate(x)
    with torch.no_grad():
        gate.balance_bias.add_(torch.linspace(-0.5, 0.5, cfg.num_routed_experts))
    shifted = gate(x)
    # The *selection* may change, but the reported gate values must always equal
    # the affinity of the selected experts, renormalised.
    for t in range(5):
        idx = shifted.topk_indices[t]
        expected = base.scores[t].gather(0, idx)
        expected = expected / expected.sum() * cfg.route_scale
        assert torch.allclose(shifted.topk_weights[t], expected, atol=1e-6)


def test_balance_bias_has_no_gradient():
    cfg = make_cfg()
    gate = MoEGate(cfg)
    out = gate(torch.randn(4, cfg.hidden_size))
    loss = out.topk_weights.sum() + out.z_loss
    loss.backward()
    assert gate.balance_bias.requires_grad is False
    assert gate.balance_bias.grad is None
    assert gate.weight.grad is not None


def test_sparse_dispatch_matches_dense_reference():
    cfg = make_cfg()
    experts = StackedExperts(cfg)
    x = torch.randn(11, cfg.hidden_size)
    gate = MoEGate(cfg)
    r = gate(x)
    experts.impl = "auto"
    sparse = experts(x, r.topk_indices, r.topk_weights)
    experts.impl = "dense"
    dense = experts(x, r.topk_indices, r.topk_weights)
    assert torch.allclose(sparse, dense, atol=1e-5)


def test_dispatch_gradient_accumulates_per_expert():
    cfg = make_cfg()
    experts = StackedExperts(cfg)
    x = torch.randn(9, cfg.hidden_size, requires_grad=True)
    idx = torch.zeros(9, cfg.num_experts_per_tok, dtype=torch.long)  # everyone -> expert 0
    w = torch.full((9, cfg.num_experts_per_tok), 1.0 / cfg.num_experts_per_tok)
    out = experts(x, idx, w)
    out.sum().backward()
    assert experts.down_proj.grad[0].abs().sum() > 0
    assert experts.down_proj.grad[1].abs().sum() == 0
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_expert_parameter_layout():
    cfg = make_cfg()
    experts = StackedExperts(cfg)
    assert experts.gate_proj.shape == (cfg.num_routed_experts, cfg.moe_intermediate_size, cfg.hidden_size)
    assert experts.down_proj.shape == (cfg.num_routed_experts, cfg.hidden_size, cfg.moe_intermediate_size)
    assert experts.num_parameters() == cfg.num_routed_experts * cfg.expert_parameters()


def test_shared_experts_have_exact_parameter_count():
    cfg = make_cfg()
    shared = SharedExperts(cfg)
    n = sum(p.numel() for p in shared.parameters())
    assert n == cfg.num_shared_experts * cfg.expert_parameters()


def test_aux_loss_free_bias_reduces_load_imbalance():
    """Routing skew must shrink when the bias update is applied repeatedly."""
    # proportional rule: delta = rate * (E * load - 1); rate 0.05/8 == an
    # absolute-error gain of 0.05 for E = 8.
    cfg = make_cfg(num_routed_experts=8, num_experts_per_tok=2, router_bias_update_rate=0.05 / 8)
    gate = MoEGate(cfg)
    # A skewed input distribution: expert logits are dominated by the first dims,
    # so the initial router collapses onto a couple of experts.
    torch.manual_seed(0)
    with torch.no_grad():
        gate.weight.zero_()
        gate.weight[:, 0] = torch.linspace(2.0, -2.0, cfg.num_routed_experts)
    x = torch.randn(256, cfg.hidden_size)
    x[:, 0] += 1.0

    def deviation() -> float:
        with torch.no_grad():
            r = gate(x)
        load = r.counts.float() / r.counts.sum()
        return float((load - 1.0 / cfg.num_routed_experts).abs().sum())

    before = deviation()
    history = [before]
    for _ in range(300):
        with torch.no_grad():
            r = gate(x)
        gate.update_balance_bias(r.counts, beta=0.0)  # instantaneous load
        history.append(deviation())
    after = history[-1]

    assert before > 0.5, before
    assert after < before * 0.05, (before, after, history[::50])
    # monotone-ish convergence: no blow-up at any point
    assert max(history) <= before + 1e-6


def test_bias_update_direction():
    cfg = make_cfg(num_routed_experts=8, num_experts_per_tok=2, router_bias_update_rate=0.1)
    gate = MoEGate(cfg)
    counts = torch.tensor([100, 0, 0, 0, 0, 0, 0, 0])
    before = gate.balance_bias.clone()
    gate.update_balance_bias(counts)
    # The overloaded expert's bias goes down, the idle experts' biases go up.
    assert gate.balance_bias[0] < before[0]
    assert gate.balance_bias[1] > before[1]


def test_load_ema_is_an_ema():
    cfg = make_cfg(num_routed_experts=4, num_experts_per_tok=1)
    gate = MoEGate(cfg)
    gate.update_balance_bias(torch.tensor([4, 0, 0, 0]), beta=0.5)
    # ema = 0.5 * uniform + 0.5 * [1,0,0,0]
    assert torch.allclose(gate.load_ema, torch.tensor([0.625, 0.125, 0.125, 0.125]))


def test_sequence_level_z_loss_gradient():
    cfg = make_cfg()
    gate = MoEGate(cfg)
    out = gate(torch.randn(6, cfg.hidden_size))
    assert out.z_loss.item() > 0
    out.z_loss.backward()
    assert gate.weight.grad is not None
    assert torch.isfinite(gate.weight.grad).all()


def test_softmax_gate_fn_supported():
    cfg = make_cfg(gate_fn="softmax")
    gate = MoEGate(cfg)
    out = gate(torch.randn(3, cfg.hidden_size))
    assert torch.isfinite(out.topk_weights).all()
    assert torch.allclose(out.topk_weights.sum(-1), torch.full((3,), cfg.route_scale), atol=1e-5)


def test_moe_block_accumulates_load_and_updates():
    cfg = make_cfg()
    block = MoEBlock(cfg)
    block.train()
    h = torch.randn(2, 6, cfg.hidden_size)
    out, aux = block(h)
    assert out.shape == h.shape
    assert block.gate.accum_counts.sum().item() == 2 * 6 * cfg.num_experts_per_tok
    block.update_balance_bias()
    assert block.gate.accum_counts.sum().item() == 0
    assert block.gate.update_count.item() == 1
    assert aux["router_entropy"].item() > 0


def test_routing_is_deterministic_in_eval():
    cfg = make_cfg()
    torch.manual_seed(1)
    block = MoEBlock(cfg).eval()
    h = torch.randn(1, 5, cfg.hidden_size)
    with torch.no_grad():
        a, _ = block(h)
        b, _ = block(h)
    assert torch.equal(a, b)


def test_top_k_is_respected_exactly():
    cfg = make_cfg()
    gate = MoEGate(cfg)
    out = gate(torch.randn(32, cfg.hidden_size))
    for row in out.topk_indices:
        assert len(set(row.tolist())) == cfg.num_experts_per_tok
    assert out.counts.sum().item() == 32 * cfg.num_experts_per_tok
