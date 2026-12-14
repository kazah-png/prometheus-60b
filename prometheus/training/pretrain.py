"""End-to-end pre-training loop: data -> model -> FSDP2 x EP -> Muon/AdamW.

This module wires the pieces of :mod:`prometheus.training` into one runnable
loop.  The same code path runs

* single-process on a CPU or one GPU (the parallel plan collapses to 1x1), and
* under ``torchrun`` with ``WORLD_SIZE = dp_shard * cp * ep`` ranks, where
  :func:`~prometheus.training.distributed.parallelize_model` applies FSDP2,
  context parallelism (K/V all-gather) and expert parallelism (token
  all-to-all) on a ``[dp_shard, cp, ep]`` mesh.

Per optimizer step it

1. draws ``dp_shard * ep * micro_batch * grad_accum`` packed rows from a
   deterministic permutation (each data stream takes a disjoint slice, so
   resuming at step ``s`` reproduces exactly the same data); with ``cp > 1``
   the ``cp`` ranks of a stream split every row
   (:mod:`prometheus.training.context_parallel`),
2. masks cross-document / padding targets, runs forward + backward with
   optional bf16 autocast (CUDA only) and selective activation checkpointing,
3. rescales expert-parallel gradients, clips the *global* gradient norm and
   steps the Muon/AdamW hybrid under the warmup + cosine schedule,
4. every ``bias_update_interval`` steps applies the aux-loss-free router-bias
   update with expert loads all-reduced across ranks,
5. logs measured metrics (loss, lr, grad-norm, tokens/s on *this* host) to
   ``metrics.jsonl`` and writes resumable per-rank checkpoints.

Example (CPU smoke run, a few minutes)::

    python -m prometheus.training.pretrain --model-config tiny --steps 60 \
        --seq-len 128 --micro-batch-size 4 --out-dir runs/tiny

    torchrun --nproc-per-node 4 -m prometheus.training.pretrain \
        --model-config tiny --dp-shard 2 --ep 2 --steps 20 --out-dir runs/ep

    torchrun --nproc-per-node 2 -m prometheus.training.pretrain \
        --model-config tiny --cp 2 --seq-len 256 --steps 20 --out-dir runs/cp
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union

import torch

from ..model.config import PrometheusConfig, RopeConfig, load_config
from ..model.transformer import PrometheusForCausalLM
from .context_parallel import cp_scaled_loss, shard_batch_for_cp
from .dataloader import (
    PackedSequenceDataset,
    TokenizedCorpus,
    block_diagonal_mask,
    mask_cross_document_labels,
    write_synthetic_corpus,
)
from .distributed import (
    ParallelConfig,
    ParallelPlan,
    ParallelState,
    ep_aware_grad_norm,
    enable_activation_checkpointing,
    init_distributed_from_env,
    is_distributed,
    parallelize_model,
    scale_expert_gradients,
    synchronized_balance_update,
)
from .optimizer import build_optimizer


def tiny_config() -> PrometheusConfig:
    """~0.8M-parameter MoE with the production topology (dense prefix, shared + routed experts)."""
    return PrometheusConfig(
        vocab_size=512,
        hidden_size=128,
        num_hidden_layers=3,
        num_dense_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_routed_experts=8,
        num_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        dense_intermediate_size=256,
        max_position_embeddings=1024,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=1024),
    )


@dataclass
class PretrainArgs:
    model_config: Union[str, PrometheusConfig] = "tiny"
    train_config: Optional[str] = None
    steps: int = 50
    seq_len: int = 128
    micro_batch_size: int = 4
    grad_accum_steps: int = 1
    warmup_steps: int = 5
    adamw_lr: float = 3e-3
    muon_lr: float = 0.02
    min_lr_ratio: float = 0.1
    grad_clip: float = 1.0
    weight_decay: float = 0.0
    tokens_path: Optional[str] = None
    index_path: Optional[str] = None
    synthetic_docs: int = 512
    synthetic_kind: str = "affine"
    out_dir: str = "runs/pretrain"
    ckpt_every: int = 0
    resume: bool = True
    log_every: int = 10
    seed: int = 1337
    bias_update_interval: int = 1
    activation_checkpointing: str = "none"  # none | selective | full
    checkpoint_layers: List[int] = field(default_factory=list)
    dp_shard: int = 1
    ep: int = 1
    cp: int = 1
    device: str = "auto"
    dtype: str = "float32"  # float32 | bfloat16 (autocast, CUDA only)
    loss_chunk_size: int = 0  # >0: fused chunked cross-entropy (never materialises full logits)
    quiet: bool = False

    def resolved_model_config(self) -> PrometheusConfig:
        if isinstance(self.model_config, PrometheusConfig):
            return self.model_config
        if self.model_config == "tiny":
            return tiny_config()
        if self.model_config == "debug":
            return load_config(None)
        return PrometheusConfig.from_yaml(self.model_config)


def apply_train_yaml(args: PretrainArgs, path: str) -> PretrainArgs:
    """Overlay ``run`` / ``parallel`` / ``optimizer`` / ``moe`` fields of a training YAML."""
    import yaml

    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    run, par, opt, moe = (doc.get(k, {}) or {} for k in ("run", "parallel", "optimizer", "moe"))
    args.steps = int(run.get("max_steps", args.steps))
    args.seq_len = int(run.get("seq_len", args.seq_len))
    args.micro_batch_size = int(run.get("micro_batch_size", args.micro_batch_size))
    args.grad_accum_steps = int(run.get("grad_accum_steps", args.grad_accum_steps))
    args.seed = int(run.get("seed", args.seed))
    args.log_every = int(run.get("log_every", args.log_every))
    args.ckpt_every = int(run.get("ckpt_every", args.ckpt_every))
    args.out_dir = str(run.get("out_dir", args.out_dir))
    args.dtype = str(run.get("dtype", args.dtype))
    args.loss_chunk_size = int(run.get("loss_chunk_size", args.loss_chunk_size))
    args.dp_shard = int(par.get("dp_shard", args.dp_shard))
    args.ep = int(par.get("ep", args.ep))
    args.cp = int(par.get("cp", args.cp))
    args.activation_checkpointing = str(par.get("activation_checkpointing", args.activation_checkpointing))
    args.checkpoint_layers = list(par.get("checkpoint_layers", args.checkpoint_layers))
    args.muon_lr = float(opt.get("muon", {}).get("lr", args.muon_lr))
    args.adamw_lr = float(opt.get("adamw", {}).get("lr", args.adamw_lr))
    args.weight_decay = float(opt.get("adamw", {}).get("weight_decay", args.weight_decay))
    args.grad_clip = float(opt.get("grad_clip", args.grad_clip))
    sched = opt.get("schedule", {}) or {}
    args.warmup_steps = int(sched.get("warmup_steps", args.warmup_steps))
    args.min_lr_ratio = float(sched.get("min_lr_ratio", args.min_lr_ratio))
    args.bias_update_interval = int(moe.get("bias_update_interval", args.bias_update_interval))
    return args


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
class StepBatches:
    """Deterministic global batching: ``batch(step, micro)`` for this rank."""

    def __init__(self, ds: PackedSequenceDataset, rank: int, world: int, micro_batch: int, accum: int, seed: int):
        self.ds, self.rank, self.world = ds, rank, world
        self.micro_batch, self.accum, self.seed = micro_batch, accum, seed
        self.rows_per_step = world * micro_batch * accum
        self._epoch = -1
        self._order: List[int] = []

    def _row(self, global_index: int) -> int:
        epoch, pos = divmod(global_index, len(self.ds))
        if epoch != self._epoch:
            self._order, self._epoch = self.ds.epoch_order(epoch), epoch
        return self._order[pos]

    def batch(self, step: int, micro: int) -> Dict[str, torch.Tensor]:
        base = step * self.rows_per_step + (micro * self.world + self.rank) * self.micro_batch
        rows = [self.ds[self._row(base + i)] for i in range(self.micro_batch)]
        input_ids = torch.stack([r["input_ids"] for r in rows])
        doc_ids = torch.stack([r["doc_ids"] for r in rows])
        labels = mask_cross_document_labels(torch.stack([r["labels"] for r in rows]), doc_ids)
        attn_bias = torch.cat([block_diagonal_mask(d, pad_id=-1) for d in doc_ids], dim=0)
        return {"input_ids": input_ids, "labels": labels, "attn_bias": attn_bias, "doc_ids": doc_ids}

    def cp_batch(self, step: int, micro: int, cp: int, cp_rank: int) -> Dict[str, torch.Tensor]:
        """This CP rank's slice of ``batch(step, micro)`` (targets pre-shifted)."""
        full = self.batch(step, micro)
        return shard_batch_for_cp(full["input_ids"], full["labels"], full["doc_ids"], cp, cp_rank)


def open_corpus(args: PretrainArgs, cfg: PrometheusConfig, rank: int) -> TokenizedCorpus:
    if args.tokens_path:
        idx = args.index_path or str(Path(args.tokens_path).with_suffix(".idx"))
        return TokenizedCorpus(Path(args.tokens_path), Path(idx))
    # Every rank writes an identical (seeded) private copy: no shared-FS race.
    stem = Path(args.out_dir) / "data" / f"synthetic_{args.synthetic_kind}_r{rank}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    bin_p, idx_p = write_synthetic_corpus(
        stem,
        n_docs=args.synthetic_docs,
        doc_len=(args.seq_len // 4, args.seq_len * 2),
        vocab_size=cfg.vocab_size,
        seed=args.seed,
        kind=args.synthetic_kind,
    )
    return TokenizedCorpus(bin_p, idx_p)


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def _ckpt_root(args: PretrainArgs) -> Path:
    return Path(args.out_dir) / "checkpoints"


def save_checkpoint(args: PretrainArgs, state: ParallelState, model, opt, step: int) -> Path:
    """Per-rank shard files (FSDP2 DTensor shards are saved as-is).

    Resuming requires the same ``dp_shard x cp x ep`` layout; a ``latest``
    pointer is written by rank 0 only after every rank has finished writing.
    """
    d = _ckpt_root(args) / f"step_{step:08d}"
    d.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "optim": opt.state_dict(), "step": step, "layout": _layout(state)},
        d / f"rank{state.rank:05d}.pt",
    )
    if is_distributed():
        torch.distributed.barrier()
    if state.is_main:
        (_ckpt_root(args) / "latest").write_text(d.name, encoding="utf-8")
    return d


def _layout(state: ParallelState) -> List[int]:
    # cp = 1 keeps the two-element layout of checkpoints written before CP existed.
    return [state.dp_size, state.ep_size] + ([state.cp_size] if state.cp_size > 1 else [])


def load_checkpoint(args: PretrainArgs, state: ParallelState, model, opt) -> int:
    latest = _ckpt_root(args) / "latest"
    if not (args.resume and latest.exists()):
        return 0
    path = _ckpt_root(args) / latest.read_text(encoding="utf-8").strip() / f"rank{state.rank:05d}.pt"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if list(blob["layout"]) != _layout(state):
        raise ValueError(f"checkpoint layout {blob['layout']} != current {_layout(state)}")
    model.load_state_dict(blob["model"])
    opt.load_state_dict(blob["optim"])
    return int(blob["step"])


# --------------------------------------------------------------------------- #
# Loop
# --------------------------------------------------------------------------- #
def _device(args: PretrainArgs) -> torch.device:
    if args.device != "auto":
        return torch.device(args.device)
    if torch.cuda.is_available():
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    return torch.device("cpu")


def _mean_over_ranks(x: float) -> float:
    if not is_distributed():
        return x
    t = torch.tensor([x], dtype=torch.float64)
    if torch.cuda.is_available() and torch.distributed.get_backend() == "nccl":
        t = t.cuda()
    torch.distributed.all_reduce(t)
    return float(t.item()) / torch.distributed.get_world_size()


def _load_deviation(model) -> float:
    blocks = model.moe_layers()
    if not blocks:
        return 0.0
    return sum(b.gate.load_deviation() for b in blocks) / len(blocks)


def train(args: PretrainArgs) -> List[Dict[str, float]]:
    """Run the loop; returns the per-step metric history (rank-averaged loss)."""
    rank, world = init_distributed_from_env()
    cfg = args.resolved_model_config()
    if world == 1 and (args.dp_shard * args.cp * args.ep) != 1:
        # A cluster YAML (e.g. 8x8) run on one process: keep the policy, drop the mesh.
        args.dp_shard, args.cp, args.ep = 1, 1, 1
    par = ParallelConfig(
        pp=1,
        dp_shard=args.dp_shard,
        ep=args.ep,
        tp=1,
        cp=args.cp,
        activation_checkpointing=args.activation_checkpointing,
        checkpoint_layers=tuple(args.checkpoint_layers),
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        seq_len=args.seq_len,
        dtype=args.dtype,
    )
    plan = ParallelPlan(par, cfg)
    plan.require_valid()
    device = _device(args)

    torch.manual_seed(args.seed)  # identical init on every rank before sharding
    model = PrometheusForCausalLM(cfg).to(device)
    model.train()
    ckpt_layers = enable_activation_checkpointing(model, plan)
    param_dtype = torch.bfloat16 if args.dtype == "bfloat16" else None
    state = parallelize_model(model, plan, device_type=device.type, param_dtype=param_dtype)
    opt = build_optimizer(
        model,
        muon_lr=args.muon_lr,
        adamw_lr=args.adamw_lr,
        warmup_steps=args.warmup_steps,
        max_steps=args.steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        min_lr_ratio=args.min_lr_ratio,
    )
    if state.fsdp:
        opt.grad_norm_fn = ep_aware_grad_norm(model, state)
    start = load_checkpoint(args, state, model, opt)

    corpus = open_corpus(args, cfg, rank)
    ds = PackedSequenceDataset(corpus, args.seq_len, seed=args.seed)
    batches = StepBatches(ds, state.data_rank, state.data_world, args.micro_batch_size, args.grad_accum_steps,
                          args.seed)
    cp = state.cp_size
    # Single-process CUDA runs use autocast; FSDP2 runs get bf16 compute from
    # the MixedPrecisionPolicy (fp32 master weights and reductions) instead.
    use_bf16 = args.dtype == "bfloat16" and device.type == "cuda" and not state.fsdp
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    if state.is_main and not args.quiet:
        print(
            f"[pretrain] params={sum(p.numel() for p in model.parameters()):,} (local) world={world} "
            f"dp_shard={state.dp_size} cp={cp} ep={state.ep_size} device={device} bf16={use_bf16} "
            f"ckpt_layers={ckpt_layers} start_step={start} rows/step={batches.rows_per_step}"
        )

    history: List[Dict[str, float]] = []
    for step in range(start, args.steps):
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_sum, tokens = 0.0, 0
        for micro in range(args.grad_accum_steps):
            if state.fsdp and hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(micro == args.grad_accum_steps - 1)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()
            if cp > 1:
                b = {k: v.to(device) for k, v in batches.cp_batch(step, micro, cp, state.cp_rank).items()}
                n_local = (b["labels"] != -100).sum()
                with ctx:
                    # The chunked loss path divides by max(n_local, 1), so a
                    # rank whose slice has no valid target contributes 0, not NaN.
                    out = model(
                        b["input_ids"], labels=b["labels"], position_ids=b["position_ids"],
                        attn_bias=b["attn_bias"], labels_shifted=True,
                        loss_chunk_size=args.loss_chunk_size or b["labels"].numel(),
                    )
                loss = cp_scaled_loss(out.loss, out.z_loss, n_local, cp, group=state.cp_group)
                n_tok = int(n_local)
            else:
                b = {k: v.to(device) for k, v in batches.batch(step, micro).items()}
                with ctx:
                    out = model(
                        b["input_ids"], labels=b["labels"], attn_bias=b["attn_bias"],
                        loss_chunk_size=args.loss_chunk_size or None,
                    )
                loss = out.loss
                n_tok = int((b["labels"][:, 1:] != -100).sum())
            (loss / args.grad_accum_steps).backward()
            # With cp > 1 the rank average of `loss` is the data-group mean loss.
            loss_sum += float(loss.detach()) / args.grad_accum_steps
            tokens += n_tok
        scale_expert_gradients(model, state)
        lr = opt.step()
        if args.bias_update_interval > 0 and (step + 1) % args.bias_update_interval == 0:
            synchronized_balance_update(model)
        dt = time.perf_counter() - t0
        rec = {
            "step": step + 1,
            "loss": _mean_over_ranks(loss_sum),
            "lr": lr,
            "grad_norm": opt.last_grad_norm,
            # Approximate global rate: this rank's valid targets x world size
            # (each CP rank holds 1/cp of a row's targets).
            "tokens_per_s": tokens * world / dt if dt > 0 else 0.0,
            "load_deviation": _load_deviation(model),
            "step_time_s": dt,
        }
        history.append(rec)
        if state.is_main:
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            if not args.quiet and (step == start or (step + 1) % args.log_every == 0 or step + 1 == args.steps):
                print(
                    f"step {rec['step']:>6} loss {rec['loss']:.4f} lr {lr:.2e} gnorm {rec['grad_norm']:.3f} "
                    f"load_dev {rec['load_deviation']:.3f} tok/s {rec['tokens_per_s']:.0f} (measured)"
                )
        if not math.isfinite(rec["loss"]):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        if args.ckpt_every and (step + 1) % args.ckpt_every == 0:
            save_checkpoint(args, state, model, opt, step + 1)
    return history


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PROMETHEUS pre-training loop (FSDP2 x EP, Muon/AdamW)")
    d = PretrainArgs()
    ap.add_argument("--model-config", default=d.model_config, help="tiny | debug | path to model YAML")
    ap.add_argument("--train-config", default=None, help="training YAML (run/parallel/optimizer/moe)")
    for name in ("steps", "seq_len", "micro_batch_size", "grad_accum_steps", "warmup_steps", "ckpt_every",
                 "log_every", "seed", "bias_update_interval", "dp_shard", "ep", "cp", "synthetic_docs",
                 "loss_chunk_size"):
        ap.add_argument("--" + name.replace("_", "-"), type=int, default=None)
    for name in ("adamw_lr", "muon_lr", "grad_clip", "weight_decay", "min_lr_ratio"):
        ap.add_argument("--" + name.replace("_", "-"), type=float, default=None)
    for name in ("tokens_path", "index_path", "out_dir", "device", "dtype", "activation_checkpointing",
                 "synthetic_kind"):
        ap.add_argument("--" + name.replace("_", "-"), default=None)
    ap.add_argument("--checkpoint-layers", type=int, nargs="*", default=None)
    ap.add_argument("--no-resume", action="store_true")
    ns = ap.parse_args(argv)

    args = PretrainArgs(model_config=ns.model_config)
    if ns.train_config:
        args = apply_train_yaml(args, ns.train_config)
    for k, v in vars(ns).items():
        if k in ("model_config", "train_config", "no_resume") or v is None:
            continue
        setattr(args, k, v)
    args.resume = not ns.no_resume
    history = train(args)
    if history and (not is_distributed() or torch.distributed.get_rank() == 0):
        Path(args.out_dir, "run_args.json").write_text(
            json.dumps({k: (v if not isinstance(v, PrometheusConfig) else v.to_dict()) for k, v in asdict(args).items()},
                       indent=2, default=str),
            encoding="utf-8",
        )
    if is_distributed():
        torch.distributed.destroy_process_group()
    return 0


__all__ = ["PretrainArgs", "tiny_config", "apply_train_yaml", "StepBatches", "train", "main"]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
