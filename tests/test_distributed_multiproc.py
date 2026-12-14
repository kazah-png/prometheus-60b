"""Real multi-process FSDP2 x expert-parallel verification (gloo, CPU).

Each case spawns ``dp_shard * ep`` processes.  Rank 0 also builds an unsharded
replica with the same seed and computes the *same objective* (mean of the
per-rank losses) in one process.  We then require, for every parameter:

* identical loss,
* gradients equal to the single-process gradients (after FSDP2 reduce-scatter,
  the expert-parallel all-to-all and the 1/ep expert-gradient correction),
* the EP-aware global gradient norm equal to the reference norm,
* parameters equal after one Muon + AdamW step (exercises Muon's DTensor path:
  full-matrix Newton-Schulz for 2-D shards, shard-local for expert stacks).

A second test runs the full ``pretrain.train`` loop (pure EP, bf16 FSDP2, and
2x2 with selective activation checkpointing) and checks that every rank
agrees on the loss and on the router load statistics
(which only match if expert counts are all-reduced before the bias update).
"""

from __future__ import annotations

import copy
import os
import sys
import traceback
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="torch.distributed with gloo is required",
)


def _init(rank: int, world: int, init_file: str) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["RANK"] = str(rank)
    torch.distributed.init_process_group(
        "gloo", init_method="file:///" + init_file.replace("\\", "/").lstrip("/"), rank=rank, world_size=world
    )


def _full_state(model, state, grads: bool):
    """name -> full (unsharded, all experts) tensor; collective on every rank."""
    from prometheus.training.distributed import expert_parameters

    ep_ids = {id(p) for p in expert_parameters(model)} if state.ep_size > 1 else set()
    out = {}
    for name, p in model.named_parameters():
        t = p.grad if grads else p.data
        if t is None:
            continue
        if hasattr(t, "full_tensor"):
            t = t.full_tensor()
        t = t.detach().clone()
        if id(p) in ep_ids:
            parts = [torch.empty_like(t) for _ in range(state.ep_size)]
            torch.distributed.all_gather(parts, t.contiguous(), group=state.ep_group)
            if name.endswith("gate_up_proj"):
                per = t.shape[0] // 2
                t = torch.cat([q[:per] for q in parts] + [q[per:] for q in parts], dim=0)
            else:
                t = torch.cat(parts, dim=0)
        out[name] = t
    return out


def _batch(cfg, world: int, per_rank: int, seq: int):
    g = torch.Generator().manual_seed(1234)
    return torch.randint(0, cfg.vocab_size, (world * per_rank, seq), generator=g)


def _grad_worker(rank, world, dp, ep, init_file, q):
    try:
        _init(rank, world, init_file)
        from prometheus.training.distributed import (
            ParallelConfig,
            ParallelPlan,
            ep_aware_grad_norm,
            parallelize_model,
            scale_expert_gradients,
        )
        from prometheus.training.optimizer import build_optimizer
        from prometheus.training.pretrain import tiny_config
        from prometheus.model.transformer import PrometheusForCausalLM

        cfg = tiny_config()
        torch.manual_seed(0)
        model = PrometheusForCausalLM(cfg)
        ref = copy.deepcopy(model) if rank == 0 else None
        plan = ParallelPlan(ParallelConfig(pp=1, dp_shard=dp, ep=ep, tp=1, activation_checkpointing="none"), cfg)
        state = parallelize_model(model, plan, device_type="cpu")
        opt = build_optimizer(model, muon_lr=0.02, adamw_lr=1e-3, warmup_steps=0, max_steps=10, grad_clip=0.0)
        opt.grad_norm_fn = ep_aware_grad_norm(model, state)

        per_rank, seq = 2, 16
        ids = _batch(cfg, world, per_rank, seq)
        local = ids[rank * per_rank : (rank + 1) * per_rank]
        model.train()
        loss = model(local, labels=local).loss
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
            losses = [
                ref(ids[r * per_rank : (r + 1) * per_rank], labels=ids[r * per_rank : (r + 1) * per_rank]).loss
                for r in range(world)
            ]
            ref_loss = torch.stack(losses).mean()
            ref_loss.backward()
            ref_opt = build_optimizer(ref, muon_lr=0.02, adamw_lr=1e-3, warmup_steps=0, max_steps=10, grad_clip=0.0)
            ref_grads = {n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}
            ref_opt.step()
            ref_params = {n: p.detach().clone() for n, p in ref.named_parameters()}

            def max_rel(a, b):
                worst = 0.0
                for n in b:
                    scale = b[n].abs().max().item() + 1e-12
                    worst = max(worst, (a[n] - b[n]).abs().max().item() / scale)
                return worst

            result.update(
                loss_diff=abs(dist_loss - float(ref_loss)),
                grad_keys_equal=set(grads) == set(ref_grads),
                grad_rel=max_rel(grads, ref_grads),
                norm_diff=abs(dist_norm - ref_opt.last_grad_norm) / max(ref_opt.last_grad_norm, 1e-12),
                param_rel=max_rel(params, ref_params),
            )
        q.put(result)
        torch.distributed.destroy_process_group()
    except Exception:  # pragma: no cover - reported to the parent
        q.put({"rank": rank, "ok": False, "error": traceback.format_exc()})


def _spawn(target, world, args, timeout=240):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=target, args=(r, world, *args, q)) for r in range(world)]
    for p in procs:
        p.start()
    results = []
    try:
        for _ in range(world):
            results.append(q.get(timeout=timeout))
    finally:
        for p in procs:
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
    errors = [r["error"] for r in results if not r.get("ok")]
    assert not errors, "\n".join(errors)
    return sorted(results, key=lambda r: r["rank"])


@pytest.mark.parametrize("dp,ep", [(2, 1), (1, 2), (2, 2)])
def test_fsdp2_ep_matches_single_process(tmp_path, dp, ep):
    world = dp * ep
    res = _spawn(_grad_worker, world, (dp, ep, str(tmp_path / "init")))[0]
    print(f"\n[dp={dp} ep={ep}] {res}")
    assert res["grad_keys_equal"]
    assert res["loss_diff"] < 1e-5, res
    assert res["grad_rel"] < 1e-4, res
    assert res["norm_diff"] < 1e-4, res
    # Gradients agree to ~5e-7; Newton-Schulz (5 cubic iterations on a
    # normalised matrix) amplifies that float32 noise in weakly-conditioned
    # directions, so post-step parameters agree to ~5e-5 (measured), not 1e-7.
    assert res["param_rel"] < 3e-4, res


def _loop_worker(rank, world, dp, ep, dtype, ckpt, init_file, out_dir, q):
    try:
        _init(rank, world, init_file)
        from prometheus.training.pretrain import PretrainArgs, train

        args = PretrainArgs(
            model_config="tiny", steps=12, seq_len=64, micro_batch_size=2, grad_accum_steps=2, warmup_steps=2,
            out_dir=out_dir, dp_shard=dp, ep=ep, log_every=100, quiet=True, synthetic_docs=128, dtype=dtype,
            activation_checkpointing=ckpt, checkpoint_layers=[1, 2],
            loss_chunk_size=24 if ckpt == "selective" else 0,  # fused CE under FSDP2 + EP
        )
        hist = train(args)
        q.put({"rank": rank, "ok": True, "losses": [h["loss"] for h in hist], "dev": [h["load_deviation"] for h in hist]})
        torch.distributed.destroy_process_group()
    except Exception:  # pragma: no cover
        q.put({"rank": rank, "ok": False, "error": traceback.format_exc()})


@pytest.mark.parametrize(
    "dp,ep,dtype,ckpt",
    [
        (1, 2, "float32", "none"),  # pure expert parallelism
        (2, 1, "bfloat16", "none"),  # FSDP2 MixedPrecisionPolicy (bf16 gather, fp32 reduce)
        (2, 2, "float32", "selective"),  # recomputed all-to-all + chunked cross-entropy
    ],
)
def test_pretrain_loop_distributed(tmp_path, dp, ep, dtype, ckpt):
    world = dp * ep
    res = _spawn(_loop_worker, world, (dp, ep, dtype, ckpt, str(tmp_path / "init"), str(tmp_path / "run")))
    l0 = res[0]["losses"]
    print(f"\n[loop dp={dp} ep={ep} {dtype} ckpt={ckpt}] losses={[round(x, 4) for x in l0]}")
    for other in res[1:]:
        assert other["losses"] == pytest.approx(l0, rel=1e-6), "ranks disagree on the all-reduced loss"
        assert other["dev"] == pytest.approx(res[0]["dev"], rel=1e-6), "router load statistics diverged"
    assert l0[-1] < l0[0] - 1.0, f"loss did not drop: {l0}"
