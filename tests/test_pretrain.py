"""Single-process tests of the pre-training loop and its building blocks."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from prometheus.model.transformer import PrometheusForCausalLM
from prometheus.training.distributed import ParallelConfig, ParallelPlan, enable_activation_checkpointing
from prometheus.training.optimizer import build_optimizer
from prometheus.training.pretrain import PretrainArgs, apply_train_yaml, tiny_config, train

ROOT = Path(__file__).resolve().parents[1]


def _args(tmp_path: Path, **kw) -> PretrainArgs:
    base = dict(
        model_config="tiny", steps=30, seq_len=64, micro_batch_size=4, grad_accum_steps=1, warmup_steps=3,
        out_dir=str(tmp_path / "run"), log_every=1000, quiet=True, synthetic_docs=256,
    )
    base.update(kw)
    return PretrainArgs(**base)


def test_loss_drops_on_learnable_corpus(tmp_path):
    hist = train(_args(tmp_path, steps=40))
    first = sum(h["loss"] for h in hist[:5]) / 5
    last = sum(h["loss"] for h in hist[-5:]) / 5
    assert hist[0]["loss"] == pytest.approx(torch.log(torch.tensor(512.0)).item(), abs=0.5)
    assert last < first - 2.0, [round(h["loss"], 3) for h in hist]
    assert all(h["tokens_per_s"] > 0 for h in hist)
    assert (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").count("\n") == 40


def test_resume_is_bit_exact(tmp_path):
    full = train(_args(tmp_path / "a", steps=6, ckpt_every=3))
    first = train(_args(tmp_path / "b", steps=3, ckpt_every=3))
    resumed = train(_args(tmp_path / "b", steps=6, ckpt_every=3))
    assert [h["step"] for h in resumed] == [4, 5, 6]
    assert [h["loss"] for h in first] == [h["loss"] for h in full[:3]]
    assert [h["loss"] for h in resumed] == [h["loss"] for h in full[3:]]


def test_grad_accumulation_matches_bigger_micro_batch(tmp_path):
    """2 x 2 rows accumulated == 1 x 4 rows when every row has equal token counts."""
    a = train(_args(tmp_path / "a", steps=2, micro_batch_size=4, grad_accum_steps=1, synthetic_kind="uniform"))
    b = train(_args(tmp_path / "b", steps=2, micro_batch_size=2, grad_accum_steps=2, synthetic_kind="uniform"))
    # Same rows in the same order; the loss is a mean of per-micro-batch means,
    # so it matches only up to the per-row token-count weighting.
    assert a[0]["loss"] == pytest.approx(b[0]["loss"], rel=2e-2)


def test_selective_checkpointing_gives_identical_gradients():
    cfg = tiny_config()
    torch.manual_seed(0)
    ref = PrometheusForCausalLM(cfg).train()
    torch.manual_seed(0)
    ck = PrometheusForCausalLM(cfg).train()
    plan = ParallelPlan(ParallelConfig(pp=1, dp_shard=1, ep=1, activation_checkpointing="selective",
                                       checkpoint_layers=(0, 2)), cfg)
    assert enable_activation_checkpointing(ck, plan) == [0, 2]
    assert ck.model.checkpoint_layers == frozenset({0, 2})
    ids = torch.randint(0, cfg.vocab_size, (2, 32), generator=torch.Generator().manual_seed(1))
    ref(ids, labels=ids).loss.backward()
    ck(ids, labels=ids).loss.backward()
    for (n, p), (_, q) in zip(ref.named_parameters(), ck.named_parameters()):
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, atol=1e-6, rtol=1e-5), n


def test_full_checkpointing_policy_recomputes_every_layer():
    cfg = tiny_config()
    model = PrometheusForCausalLM(cfg)
    plan = ParallelPlan(ParallelConfig(pp=1, dp_shard=1, ep=1, activation_checkpointing="full"), cfg)
    assert enable_activation_checkpointing(model, plan) == list(range(cfg.num_hidden_layers))
    assert model.model.gradient_checkpointing and model.model.checkpoint_layers is None


def test_hybrid_optimizer_applies_grad_clip():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 1))
    opt = build_optimizer(model, muon_lr=0.0, adamw_lr=0.0, warmup_steps=0, max_steps=1, grad_clip=1e-3)
    (model(torch.randn(16, 8)) * 100).sum().backward()
    opt.step()
    post = torch.stack([p.grad.norm() for p in model.parameters()]).norm().item()
    assert opt.last_grad_norm > 1e-3
    assert post == pytest.approx(1e-3, rel=1e-3)


def test_cluster_yaml_collapses_to_single_process(tmp_path):
    args = apply_train_yaml(_args(tmp_path), str(ROOT / "configs" / "training_fsdp_ep.yaml"))
    assert (args.dp_shard, args.ep) == (8, 8)
    assert args.activation_checkpointing == "selective"
    assert args.grad_clip == 1.0 and args.warmup_steps == 2000
    # run 2 steps of the tiny model with the cluster policy on one process
    args.steps, args.seq_len, args.micro_batch_size, args.grad_accum_steps = 2, 64, 2, 1
    args.out_dir, args.ckpt_every, args.dtype = str(tmp_path / "cluster"), 0, "float32"
    hist = train(args)
    assert (args.dp_shard, args.ep) == (1, 1) and len(hist) == 2


@pytest.mark.parametrize("chunk", [7, 32, 10_000])
def test_chunked_cross_entropy_matches_full_logits(chunk):
    """Fused chunked CE == materialised logits CE (loss and every gradient)."""
    cfg = tiny_config()
    torch.manual_seed(0)
    ref = PrometheusForCausalLM(cfg).train()
    torch.manual_seed(0)
    fused = PrometheusForCausalLM(cfg).train()
    ids = torch.randint(0, cfg.vocab_size, (2, 40), generator=torch.Generator().manual_seed(3))
    labels = ids.clone()
    labels[0, 5:9] = -100  # masked targets must be excluded from sum and count
    labels[1, 30:] = -100
    out_ref = ref(ids, labels=labels)
    out_fused = fused(ids, labels=labels, loss_chunk_size=chunk)
    assert out_fused.logits is None  # never materialised
    assert out_fused.loss.item() == pytest.approx(out_ref.loss.item(), rel=1e-6, abs=1e-6)
    out_ref.loss.backward()
    out_fused.loss.backward()
    for (n, p), (_, q) in zip(ref.named_parameters(), fused.named_parameters()):
        if p.grad is not None:
            assert torch.allclose(p.grad, q.grad, atol=1e-6, rtol=1e-5), n


def test_chunked_loss_in_training_loop(tmp_path):
    a = train(_args(tmp_path / "a", steps=3))
    b = train(_args(tmp_path / "b", steps=3, loss_chunk_size=50))
    for x, y in zip(a, b):
        assert y["loss"] == pytest.approx(x["loss"], rel=1e-4)
