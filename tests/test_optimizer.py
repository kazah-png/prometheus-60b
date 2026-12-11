"""Muon: orthogonalisation quality, hybrid routing, schedule shape."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from prometheus.training.optimizer import (
    CosineSchedule,
    HybridMuonAdamW,
    Muon,
    build_optimizer,
    clip_gradients,
    split_parameters,
    zeropower_via_newtonschulz5,
)


def test_newton_schulz_produces_near_orthogonal_matrix():
    torch.manual_seed(0)
    for shape in [(64, 64), (32, 96), (96, 32)]:
        g = torch.randn(*shape)
        q = zeropower_via_newtonschulz5(g, steps=5)
        # The Muon quintic (3.4445, -4.7750, 2.0315) is tuned for speed, not
        # exact convergence: singular values land in roughly [0.68, 1.13]
        # instead of exactly 1.  What matters is that the spectrum collapses.
        # Random square matrices also have a near-zero singular value that 5
        # steps cannot lift, so check the bulk of the spectrum (>= 90%).
        sv = torch.linalg.svdvals(q.float())
        assert sv.max().item() < 1.3, (shape, sv.max())
        in_band = ((sv > 0.6) & (sv < 1.25)).float().mean().item()
        assert in_band >= 0.9, (shape, in_band)


def test_newton_schulz_on_well_conditioned_input_is_tight():
    torch.manual_seed(0)
    u, _ = torch.linalg.qr(torch.randn(48, 48))
    v, _ = torch.linalg.qr(torch.randn(32, 32))
    s = torch.linspace(0.5, 2.0, 32)
    g = u[:, :32] @ torch.diag(s) @ v.T  # condition number 4
    sv = torch.linalg.svdvals(zeropower_via_newtonschulz5(g, steps=5))
    assert 0.6 < sv.min().item() and sv.max().item() < 1.25, sv


def test_newton_schulz_batched_over_experts_matches_loop():
    torch.manual_seed(1)
    g = torch.randn(5, 16, 24)
    batched = zeropower_via_newtonschulz5(g, steps=3)
    for i in range(5):
        single = zeropower_via_newtonschulz5(g[i], steps=3)
        assert torch.allclose(batched[i], single, atol=1e-5)


def test_muon_reduces_quadratic_objective():
    torch.manual_seed(0)
    target = torch.randn(32, 48)
    x = torch.nn.Parameter(torch.zeros(32, 48))
    opt = Muon([x], lr=0.2, momentum=0.9, weight_decay=0.0)
    first = None
    for _ in range(150):
        opt.zero_grad()
        loss = ((x - target) ** 2).sum()
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    # Muon takes fixed-spectral-norm steps, so it reaches a noise floor ~lr^2.
    assert loss.item() < first * 0.05, (first, loss.item())


def test_muon_rejects_vectors():
    p = torch.nn.Parameter(torch.randn(10))
    p.grad = torch.randn(10)
    opt = Muon([p])
    with pytest.raises(ValueError, match="2-D/3-D"):
        opt.step()


def test_parameter_routing():
    from prometheus.model.config import debug_config
    from prometheus.model.transformer import PrometheusForCausalLM

    with torch.device("meta"):
        model = PrometheusForCausalLM(debug_config())
    muon, adamw = split_parameters(model)
    muon_names = {n for n, _ in muon}
    adamw_names = {n for n, _ in adamw}
    assert any("q_proj" in n for n in muon_names)
    assert any("experts.gate_up_proj" in n for n in muon_names)
    assert any("embed_tokens" in n for n in adamw_names)
    assert any("norm" in n for n in adamw_names)
    assert any("gate.weight" in n for n in adamw_names)
    # The aux-loss-free balance bias is requires_grad=False: it is updated from
    # load statistics, so it must not reach *either* optimizer.
    assert not any("balance_bias" in n for n in muon_names | adamw_names)
    assert not (muon_names & adamw_names)


def test_build_optimizer_and_step_on_tiny_model():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 4))
    opt = build_optimizer(model, muon_lr=0.05, adamw_lr=0.01, warmup_steps=2, max_steps=10)
    x = torch.randn(8, 16)
    y = torch.randn(8, 4)
    losses = []
    for _ in range(8):
        opt.zero_grad()
        loss = ((model(x) - y) ** 2).mean()
        loss.backward()
        clip_gradients(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0]


def test_cosine_schedule_shape():
    s = CosineSchedule(warmup_steps=10, max_steps=110, base_lr=1.0, min_lr_ratio=0.1)
    assert s.at(0)["adamw_lr"] == pytest.approx(0.1)
    assert s.at(9)["adamw_lr"] == pytest.approx(1.0)
    mid = s.at(60)["adamw_lr"]
    assert 0.1 < mid < 1.0
    assert s.at(110)["adamw_lr"] == pytest.approx(0.1, abs=1e-6)
    assert s.at(500)["adamw_lr"] == pytest.approx(0.1, abs=1e-6)
    # monotonic after warmup
    lrs = [s.at(i)["adamw_lr"] for i in range(10, 111, 10)]
    assert all(a >= b - 1e-9 for a, b in zip(lrs, lrs[1:]))


def test_state_dict_roundtrip():
    model = nn.Linear(4, 4)
    opt = build_optimizer(model, muon_lr=0.01, adamw_lr=0.001, warmup_steps=1, max_steps=5)
    model(torch.randn(2, 4)).sum().backward()
    opt.step()
    state = opt.state_dict()
    opt2 = build_optimizer(nn.Linear(4, 4), muon_lr=0.01, adamw_lr=0.001, warmup_steps=1, max_steps=5)
    opt2.load_state_dict(state)
    assert opt2.step_count == 1


def test_grad_clip_scales_norms():
    p = nn.Parameter(torch.zeros(4))
    p.grad = torch.ones(4) * 10
    total = clip_gradients([p], 1.0)
    assert total.item() == pytest.approx(20.0)
    assert p.grad.norm().item() == pytest.approx(1.0, rel=1e-4)
