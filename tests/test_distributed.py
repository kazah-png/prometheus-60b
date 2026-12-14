"""FSDP2/EP planning arithmetic, expert sharding, and the memory model."""

from __future__ import annotations

import pytest
import torch

from prometheus.model.config import PrometheusConfig, debug_config
from prometheus.training.distributed import (
    MockDeviceMesh,
    ParallelConfig,
    ParallelPlan,
    build_device_mesh,
    build_plan,
    estimate_rank_memory,
    is_distributed,
    selective_checkpoint_modules,
    shard_experts_for_ep,
    simulate_all_to_all,
)
from prometheus.model.transformer import PrometheusForCausalLM


def test_world_size_is_the_product_of_mesh_dims():
    par = ParallelConfig(pp=2, dp_shard=4, ep=8, tp=1)
    assert par.world_size == 64


def test_expert_ranges_partition_the_expert_space(cfg_60b):
    par = ParallelConfig(dp_shard=8, ep=8, checkpoint_layers=())
    plan = build_plan(cfg_60b, par)
    ranges = [plan.expert_range(r) for r in range(8)]
    assert ranges[0] == (0, 39)
    assert ranges[-1] == (273, 312)
    # contiguous, non-overlapping, exhaustive
    for (a0, a1), (b0, b1) in zip(ranges, ranges[1:]):
        assert a1 == b0
    assert ranges[-1][1] == cfg_60b.num_routed_experts
    assert plan.ep_rank_of_expert(300) == 7


def test_invalid_ep_is_rejected(cfg_60b):
    plan = ParallelPlan(ParallelConfig(ep=7), cfg_60b)
    assert not plan.valid
    with pytest.raises(ValueError, match="divisible"):
        plan.require_valid()


def test_unknown_mesh_dim_rejected(cfg_60b):
    plan = ParallelPlan(ParallelConfig(mesh_dims=("pp", "dp_shard", "ep", "bogus")), cfg_60b)
    assert not plan.valid


def test_device_mesh_mock_when_undistributed(cfg_60b):
    plan = build_plan(cfg_60b, ParallelConfig(pp=1, dp_shard=8, ep=8))
    mesh = build_device_mesh(plan)
    assert isinstance(mesh, MockDeviceMesh)
    assert mesh.size() == 64
    assert mesh.size("ep") == 8
    assert is_distributed() is False


@pytest.mark.parametrize("ep", [1, 2, 4, 8, 8, 13])
def test_all_to_all_conserves_tokens(ep):
    if 312 % ep:
        pytest.skip("ep must divide 312")
    torch.manual_seed(0)
    idx = torch.randint(0, 312, (128, 4))
    dispatch = simulate_all_to_all(idx, ep=ep, num_experts=312)
    assert dispatch.conservation_ok
    assert dispatch.total_slots == 128 * 4
    assert dispatch.matrix.shape == (ep, ep)
    hist = dispatch.per_expert_histogram(idx)
    assert int(hist.sum()) == 512


def test_all_to_all_imbalance_is_one_when_experts_are_uniform():
    idx = torch.arange(312).repeat_interleave(2).reshape(312, 2)  # every expert twice
    dispatch = simulate_all_to_all(idx, ep=4, num_experts=312)
    assert dispatch.imbalance < 1.05


def test_expert_sharding_keeps_exactly_one_ep_fraction(cfg_debug):
    from prometheus.model.moe import MoEBlock

    model = PrometheusForCausalLM(cfg_debug)
    before = sum(
        p.numel() for layer in model.model.layers if isinstance(layer.mlp, MoEBlock) for p in layer.mlp.experts.parameters()
    )
    plan = build_plan(cfg_debug.with_(num_routed_experts=12), ParallelConfig(ep=4, dp_shard=1))
    shard_experts_for_ep(model, plan, ep_rank=2)
    after = sum(
        p.numel() for layer in model.model.layers if isinstance(layer.mlp, MoEBlock) for p in layer.mlp.experts.parameters()
    )
    assert after == before // 4
    assert model.ep_partition == (6, 9)


def test_checkpoint_policy_modes(cfg_60b):
    selective = build_plan(cfg_60b, ParallelConfig(activation_checkpointing="selective", checkpoint_layers=(0, 4, 4, 99)))
    assert selective.checkpoint_layers() == [0, 4]
    full = build_plan(cfg_60b, ParallelConfig(activation_checkpointing="full"))
    assert len(full.checkpoint_layers()) == cfg_60b.num_hidden_layers
    none = build_plan(cfg_60b, ParallelConfig(activation_checkpointing="none"))
    assert none.checkpoint_layers() == []


def test_selective_checkpoint_modules_shape(cfg_debug):
    model = PrometheusForCausalLM(cfg_debug)
    mods = selective_checkpoint_modules(model, [0, 3, 999])
    assert len(mods) == 2
    assert mods[0] is model.model.layers[0]


def test_memory_estimate_scales_with_world_size(cfg_60b):
    p64 = build_plan(cfg_60b, ParallelConfig(pp=1, dp_shard=8, ep=8))
    p128 = build_plan(cfg_60b, ParallelConfig(pp=2, dp_shard=8, ep=8))
    m64 = estimate_rank_memory(cfg_60b, p64, seq_len=8192)
    m128 = estimate_rank_memory(cfg_60b, p128, seq_len=8192)
    assert 0 < m128["weights_gib"] < m64["weights_gib"]
    assert m64["total_gib"] > m64["weights_gib"]
    # every parameter is sharded over all 64 ranks: 60.47B / 64 fp32 masters
    assert m64["weights_gib"] == pytest.approx(cfg_60b.total_parameters() / 64 * 4 / 1024**3)
    assert p64.shard_parameters(cfg_60b.total_parameters()) == cfg_60b.total_parameters() // 64
    # the separately wrapped LM head (151,936 x 4096) is the largest FSDP unit
    assert m64["unsharded_peak_gib"] == pytest.approx(2 * 151_936 * 4096 * 2 / 1024**3)
    # fused chunked cross-entropy bounds the logits term by the chunk, not the sequence
    assert m64["logits_gib"] == pytest.approx(8192 * 151_936 * 8 / 1024**3)
    chunked = estimate_rank_memory(cfg_60b, p64, seq_len=32768, loss_chunk_size=2048)
    assert chunked["logits_gib"] == pytest.approx(2048 * 151_936 * 8 / 1024**3)


def test_memory_estimate_is_additive(cfg_60b):
    plan = build_plan(cfg_60b, ParallelConfig())
    m = estimate_rank_memory(cfg_60b, plan, seq_len=32768)
    parts = sum(v for k, v in m.items() if k != "total_gib")
    assert m["total_gib"] == pytest.approx(parts)
    assert m["kv_cache_gib"] == 0.0  # training without rollouts keeps no KV cache
    with_kv = estimate_rank_memory(cfg_60b, plan, seq_len=32768, rollout_kv=True)
    assert with_kv["kv_cache_gib"] > 0 and with_kv["total_gib"] > m["total_gib"]


def test_parallel_config_from_yaml(tmp_path):
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    par = ParallelConfig.from_yaml(root / "configs" / "training_fsdp_ep.yaml")
    assert par.ep == 8 and par.dp_shard == 8
    assert par.seq_len == 8192
    assert par.world_size == 64
    assert par.muon_lr == pytest.approx(0.02)
