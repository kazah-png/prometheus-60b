"""Context parallelism: index arithmetic, masks, loss scaling and real multi-rank runs.

The single-process tests check the pieces that need no collective.  The
multi-process tests spawn 2-4 gloo ranks on the CPU and compare gradients,
post-step parameters and the training loop's per-step loss against a
single-process reference that sees the whole sequence.
"""

from __future__ import annotations

import copy
import traceback

import pytest
import torch
from test_distributed_multiproc import _full_state, _init, _spawn

from prometheus.model.transformer import PrometheusForCausalLM
from prometheus.training.context_parallel import (
    cp_attention_bias,
    cp_causal_work,
    cp_key_order,
    cp_scaled_loss,
    cp_shard_indices,
    shard_batch_for_cp,
    shift_targets,
)
from prometheus.training.dataloader import block_diagonal_mask, mask_cross_document_labels
from prometheus.training.distributed import ParallelConfig, ParallelPlan, estimate_rank_memory
from prometheus.training.pretrain import tiny_config


def _packed_rows(cfg, rows: int, seq: int, seed: int = 7):
    """Random packed rows: several documents per row and a padded tail on some rows."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, cfg.vocab_size, (rows, seq), generator=g)
    docs = torch.empty(rows, seq, dtype=torch.long)
    for r in range(rows):
        cuts = sorted(torch.randperm(seq - 2, generator=g)[:3].add(1).tolist())
        bounds = [0, *cuts, seq]
        for d, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            docs[r, a:b] = d + 10 * r
        if r % 2 == 0:  # padded tail
            docs[r, bounds[-2]:] = -1
            ids[r, bounds[-2]:] = 0
    labels = mask_cross_document_labels(ids, docs)
    return ids, labels, docs


# --------------------------------------------------------------------------- #
# Single process
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cp", [1, 2, 3, 4])
def test_shard_indices_partition_the_sequence(cp):
    seq = 48
    shards = [cp_shard_indices(seq, cp, r) for r in range(cp)]
    assert all(len(s) == seq // cp for s in shards)
    assert all(bool((s[1:] > s[:-1]).all()) for s in shards)  # ascending
    assert sorted(torch.cat(shards).tolist()) == list(range(seq))
    assert torch.equal(cp_key_order(seq, cp), torch.cat(shards))


def test_shard_indices_reject_bad_layouts():
    with pytest.raises(ValueError):
        cp_shard_indices(30, 4, 0)  # 30 % 8 != 0
    with pytest.raises(ValueError):
        cp_shard_indices(32, 2, 2)


def test_mirrored_chunks_balance_causal_work():
    seq, cp = 4096, 8
    work = cp_causal_work(seq, cp)
    # Chunk r pairs with chunk 2cp-1-r, so every rank does exactly the same work.
    assert len(set(work)) == 1
    assert sum(work) == seq * (seq + 1) // 2
    # A contiguous split would give the last rank ~2cp-1 times the first's work.
    per = seq // cp
    contiguous = [sum(range(r * per + 1, (r + 1) * per + 1)) for r in range(cp)]
    assert contiguous[-1] / contiguous[0] > 2 * cp - 2


def test_plan_validates_cp():
    cfg = tiny_config()
    assert not ParallelPlan(ParallelConfig(dp_shard=1, ep=1, cp=4, seq_len=100), cfg).valid
    assert ParallelPlan(ParallelConfig(dp_shard=1, ep=1, cp=4, seq_len=128), cfg).valid
    assert ParallelPlan(ParallelConfig(dp_shard=2, ep=2, cp=2, seq_len=64), cfg).config.world_size == 8


def test_cp_mask_is_the_permuted_block_diagonal_mask():
    cfg = tiny_config()
    ids, labels, docs = _packed_rows(cfg, rows=3, seq=48)
    full = torch.cat([block_diagonal_mask(d) for d in docs], dim=0)  # [B, 1, T, T]
    for cp in (2, 3, 4):
        keys = cp_key_order(48, cp)
        for r in range(cp):
            idx = cp_shard_indices(48, cp, r)
            got = cp_attention_bias(idx, keys, docs[:, idx], docs[:, keys])
            assert torch.equal(got, full[:, :, idx][:, :, :, keys]), (cp, r)
            assert bool(torch.isfinite(got).any(-1).all()), "a query row is fully masked"


def test_shift_targets_matches_internal_shift():
    labels = torch.arange(12).view(2, 6)
    t = shift_targets(labels)
    assert torch.equal(t[:, :-1], labels[:, 1:])
    assert bool((t[:, -1] == -100).all())


def test_permuted_sequence_reproduces_the_loss():
    """Keys in rank-major order + global positions + pre-shifted targets give
    the same loss and gradients as the ordinary forward (what CP relies on)."""
    cfg = tiny_config()
    torch.manual_seed(0)
    model = PrometheusForCausalLM(cfg)
    ids, labels, docs = _packed_rows(cfg, rows=2, seq=32)
    bias = torch.cat([block_diagonal_mask(d) for d in docs], dim=0)
    ref = model(ids, labels=labels, attn_bias=bias)
    ref.loss.backward()
    ref_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.zero_grad()

    order = cp_key_order(32, 4)
    shifted = shift_targets(labels)
    out = model(
        ids[:, order], labels=shifted[:, order], position_ids=order.expand(2, -1),
        attn_bias=bias[:, :, order][:, :, :, order], labels_shifted=True, loss_chunk_size=16,
    )
    assert float(out.loss.detach()) == pytest.approx(float(ref.loss.detach()), rel=1e-5)
    out.loss.backward()
    for n, g in ref_grads.items():
        torch.testing.assert_close(dict(model.named_parameters())[n].grad, g, rtol=1e-4, atol=1e-6)


def test_cp_scaled_loss_recombines_to_the_group_mean(monkeypatch):
    # Two ranks: CE means 2.0 over 3 targets and 4.0 over 1 target, z-losses 0.1 / 0.3.
    # The model's local loss is CE mean + z-loss.  Emulate the all-reduce of N.
    counts = {"other": 0}
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda t, group=None: t.add_(counts["other"]))
    counts["other"] = 1
    l0 = cp_scaled_loss(torch.tensor(2.1), torch.tensor(0.1), torch.tensor(3), 2, group="cp")
    counts["other"] = 3
    l1 = cp_scaled_loss(torch.tensor(4.3), torch.tensor(0.3), torch.tensor(1), 2, group="cp")
    group_loss = (2.0 * 3 + 4.0 * 1) / 4 + (0.1 + 0.3) / 2
    assert float(l0 + l1) / 2 == pytest.approx(group_loss)
    # A rank with no valid target (chunked loss = 0 / max(0, 1)) contributes only its z-loss.
    counts["other"] = 4
    empty = cp_scaled_loss(torch.tensor(0.2), torch.tensor(0.2), torch.tensor(0), 2, group="cp")
    assert float(empty) == pytest.approx(0.2)


def test_memory_model_divides_activations_by_cp():
    from pathlib import Path

    from prometheus.model.config import load_config

    cfg = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "prometheus_60b_a3_5b.yaml"))
    base = dict(dp_shard=16, ep=4, seq_len=32768)
    m1 = estimate_rank_memory(cfg, ParallelPlan(ParallelConfig(cp=1, **base), cfg), loss_chunk_size=2048)
    m4 = estimate_rank_memory(cfg, ParallelPlan(ParallelConfig(cp=4, **base), cfg), loss_chunk_size=2048)
    assert m4["activations_gib"] == pytest.approx(m1["activations_gib"] / 4)
    assert m4["weights_gib"] == pytest.approx(m1["weights_gib"] / 4)  # 4x more ranks
    assert m1["cp_kv_gib"] == 0.0 and m4["cp_kv_gib"] > 0.0
    assert m4["total_gib"] < m1["total_gib"]
    dense = estimate_rank_memory(cfg, ParallelPlan(ParallelConfig(cp=4, **base), cfg), dense_mask=True)
    assert dense["attn_mask_gib"] == pytest.approx(32768 / 4 * 32768 * 4 / 1024**3)


# --------------------------------------------------------------------------- #
# Multi-process (gloo, CPU)
# --------------------------------------------------------------------------- #
def _cp_grad_worker(rank, world, dp, cp, ep, init_file, q):
    try:
        _init(rank, world, init_file)
        from prometheus.training.distributed import (
            ep_aware_grad_norm,
            parallelize_model,
            scale_expert_gradients,
        )
        from prometheus.training.optimizer import build_optimizer

        cfg = tiny_config()
        torch.manual_seed(0)
        model = PrometheusForCausalLM(cfg)
        ref = copy.deepcopy(model) if rank == 0 else None
        seq, per_group = 32, 2
        plan = ParallelPlan(
            ParallelConfig(pp=1, dp_shard=dp, ep=ep, cp=cp, tp=1, seq_len=seq, activation_checkpointing="none"), cfg
        )
        state = parallelize_model(model, plan, device_type="cpu")
        opt = build_optimizer(model, muon_lr=0.02, adamw_lr=1e-3, warmup_steps=0, max_steps=10, grad_clip=0.0)
        opt.grad_norm_fn = ep_aware_grad_norm(model, state)

        groups = state.data_world
        ids, labels, docs = _packed_rows(cfg, rows=groups * per_group, seq=seq)
        rows = slice(state.data_rank * per_group, (state.data_rank + 1) * per_group)
        b = shard_batch_for_cp(ids[rows], labels[rows], docs[rows], cp, state.cp_rank)
        n_local = (b["labels"] != -100).sum()
        model.train()
        out = model(
            b["input_ids"], labels=b["labels"], position_ids=b["position_ids"], attn_bias=b["attn_bias"],
            labels_shifted=True, loss_chunk_size=b["labels"].numel(),
        )
        loss = cp_scaled_loss(out.loss, out.z_loss, n_local, cp, group=state.cp_group)
        loss.backward()
        scale_expert_gradients(model, state)
        loss_t = loss.detach().clone()
        torch.distributed.all_reduce(loss_t)
        dist_loss = float(loss_t) / world

        grads = _full_state(model, state, grads=True)
        opt.step()
        dist_norm = opt.last_grad_norm
        params = _full_state(model, state, grads=False)

        result = {"rank": rank, "ok": True}
        if rank == 0:
            ref.train()
            losses = []
            for g in range(groups):
                sl = slice(g * per_group, (g + 1) * per_group)
                bias = torch.cat([block_diagonal_mask(d) for d in docs[sl]], dim=0)
                losses.append(ref(ids[sl], labels=labels[sl], attn_bias=bias).loss)
            ref_loss = torch.stack(losses).mean()
            ref_loss.backward()
            ref_opt = build_optimizer(ref, muon_lr=0.02, adamw_lr=1e-3, warmup_steps=0, max_steps=10, grad_clip=0.0)
            ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}
            ref_opt.step()
            ref_params = {n: p.detach().clone() for n, p in ref.named_parameters()}

            def max_rel(a, b_):
                worst = 0.0
                for n in b_:
                    scale = b_[n].abs().max().item() + 1e-12
                    worst = max(worst, (a[n] - b_[n]).abs().max().item() / scale)
                return worst

            result.update(
                loss_diff=abs(dist_loss - float(ref_loss.detach())),
                grad_keys_equal=set(grads) == set(ref_grads),
                grad_rel=max_rel(grads, ref_grads),
                norm_diff=abs(dist_norm - ref_opt.last_grad_norm) / max(ref_opt.last_grad_norm, 1e-12),
                param_rel=max_rel(params, ref_params),
            )
        q.put(result)
        torch.distributed.destroy_process_group()
    except Exception:  # pragma: no cover - reported to the parent
        q.put({"rank": rank, "ok": False, "error": traceback.format_exc()})


@pytest.mark.parametrize("dp,cp,ep", [(1, 2, 1), (2, 2, 1), (1, 2, 2), (1, 4, 1)])
def test_context_parallel_matches_single_process(tmp_path, dp, cp, ep):
    world = dp * cp * ep
    res = _spawn(_cp_grad_worker, world, (dp, cp, ep, str(tmp_path / "init")))[0]
    print(f"\n[dp={dp} cp={cp} ep={ep}] {res}")
    assert res["grad_keys_equal"]
    assert res["loss_diff"] < 1e-5, res
    assert res["grad_rel"] < 1e-4, res
    assert res["norm_diff"] < 1e-4, res
    assert res["param_rel"] < 3e-4, res  # Newton-Schulz amplification, see test_distributed_multiproc


def _cp_loop_worker(rank, world, cp, ep, steps, ckpt, init_file, out_dir, q):
    try:
        _init(rank, world, init_file)
        from prometheus.training.pretrain import PretrainArgs, train

        args = PretrainArgs(
            model_config="tiny", steps=steps, seq_len=64, micro_batch_size=2, grad_accum_steps=2, warmup_steps=2,
            out_dir=out_dir, cp=cp, ep=ep, log_every=100, quiet=True, synthetic_docs=128,
            activation_checkpointing=ckpt, checkpoint_layers=[1, 2],
            loss_chunk_size=24 if ckpt == "selective" else 0,
        )
        hist = train(args)
        q.put({"rank": rank, "ok": True, "losses": [h["loss"] for h in hist], "dev": [h["load_deviation"] for h in hist]})
        torch.distributed.destroy_process_group()
    except Exception:  # pragma: no cover
        q.put({"rank": rank, "ok": False, "error": traceback.format_exc()})


def test_pretrain_loop_cp_matches_single_process(tmp_path):
    from prometheus.training.pretrain import PretrainArgs, train

    ref = train(PretrainArgs(
        model_config="tiny", steps=6, seq_len=64, micro_batch_size=2, grad_accum_steps=2, warmup_steps=2,
        out_dir=str(tmp_path / "ref"), log_every=100, quiet=True, synthetic_docs=128,
    ))
    ref_losses = [h["loss"] for h in ref]
    res = _spawn(_cp_loop_worker, 2, (2, 1, 6, "none", str(tmp_path / "init"), str(tmp_path / "cp")))
    print(f"\n[loop cp=2] ref={[round(x, 5) for x in ref_losses]} cp={[round(x, 5) for x in res[0]['losses']]}")
    for r in res:
        assert r["losses"] == pytest.approx(ref_losses, rel=2e-5, abs=2e-5), r["losses"]
        assert r["dev"] == pytest.approx(res[0]["dev"], rel=1e-6)


def test_pretrain_loop_cp_ep_with_recompute(tmp_path):
    """cp=2 x ep=2: checkpointed layers re-run the K/V all-gather and the token
    all-to-all in backward, and the chunked cross-entropy is recomputed too."""
    res = _spawn(_cp_loop_worker, 4, (2, 2, 12, "selective", str(tmp_path / "init"), str(tmp_path / "run")))
    l0 = res[0]["losses"]
    print(f"\n[loop cp=2 ep=2 selective] losses={[round(x, 4) for x in l0]}")
    for other in res[1:]:
        assert other["losses"] == pytest.approx(l0, rel=1e-6), "ranks disagree on the all-reduced loss"
        assert other["dev"] == pytest.approx(res[0]["dev"], rel=1e-6), "router load statistics diverged"
    assert l0[-1] < l0[0] - 1.0, f"loss did not drop: {l0}"
