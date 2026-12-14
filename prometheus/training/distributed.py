"""FSDP2 + Expert Parallelism planning for PROMETHEUS-60B pre-training.

This module is the *arithmetic and plumbing* of distributed training, written so
that every decision can be unit-tested on a single CPU process:

* ``ParallelPlan`` validates the 3-D mesh ``[pp, dp_shard, ep]`` against the
  model (312 experts must divide by EP; DP sharding must divide the world),
* ``expert_range`` says which experts a rank owns,
* ``simulate_all_to_all`` computes the exact dispatch matrix — how many token
  slots each rank sends to each expert rank — and verifies the conservation law
  ``sum(dispatch) == tokens * top_k``,
* ``apply_fsdp2`` calls ``torch.distributed.fsdp.fully_shard`` (FSDP2) per
  decoder block when a process group exists, and is a no-op otherwise,
* ``parallelize_model`` executes FSDP2 x context parallelism x expert
  parallelism on a real process group (verified against a single-process
  reference with 2-4 gloo ranks),
* ``estimate_rank_memory`` derives per-rank weight/gradient/optimizer/
  activation bytes for exactly that layout, so the sizing guide is
  quantitative (derived, not measured on a cluster).

Nothing here pretends a multi-node run happened: ``is_distributed()`` is False on
this machine and the mock mesh keeps identical shapes, so tests exercise the real
code paths without a cluster.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..model.config import PrometheusConfig

GIB = 1024**3


# --------------------------------------------------------------------------- #
# Plan
# --------------------------------------------------------------------------- #
@dataclass
class ParallelConfig:
    pp: int = 1
    dp_shard: int = 8
    ep: int = 8
    tp: int = 1
    cp: int = 1  # context parallelism: ranks sharing one sequence
    mesh_dims: Tuple[str, ...] = ("pp", "dp_shard", "ep")
    activation_checkpointing: str = "selective"  # "none" | "selective" | "full"
    checkpoint_layers: Tuple[int, ...] = (0, 12, 24, 36, 47)
    muon_lr: float = 0.02
    adamw_lr: float = 3e-4
    micro_batch_size: int = 1
    grad_accum_steps: int = 32
    seq_len: int = 8192
    dtype: str = "bfloat16"

    @property
    def world_size(self) -> int:
        return self.pp * self.dp_shard * self.cp * self.ep * self.tp

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ParallelConfig":
        import yaml

        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        par = doc.get("parallel", {})
        run = doc.get("run", {})
        opt = doc.get("optimizer", {})
        return cls(
            pp=int(par.get("pp", 1)),
            dp_shard=int(par.get("dp_shard", 1)),
            ep=int(par.get("ep", 1)),
            tp=int(par.get("tp", 1)),
            cp=int(par.get("cp", 1)),
            mesh_dims=tuple(par.get("mesh_dims", ["pp", "dp_shard", "ep"])),
            activation_checkpointing=str(par.get("activation_checkpointing", "selective")),
            checkpoint_layers=tuple(par.get("checkpoint_layers", ())),
            muon_lr=float(opt.get("muon", {}).get("lr", 0.02)),
            adamw_lr=float(opt.get("adamw", {}).get("lr", 3e-4)),
            micro_batch_size=int(run.get("micro_batch_size", 1)),
            grad_accum_steps=int(run.get("grad_accum_steps", 1)),
            seq_len=int(run.get("seq_len", 8192)),
            dtype=str(run.get("dtype", "bfloat16")),
        )


@dataclass
class ParallelPlan:
    """Validated plan: mesh shape, expert ownership, checkpoint policy."""

    config: ParallelConfig
    model: PrometheusConfig
    experts_per_rank: int = field(init=False)
    errors: List[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.model.num_routed_experts % self.config.ep:
            self.errors.append(
                f"num_routed_experts={self.model.num_routed_experts} is not divisible by ep={self.config.ep}"
            )
        if self.config.cp < 1:
            self.errors.append(f"cp={self.config.cp} must be >= 1")
        elif self.config.cp > 1 and self.config.seq_len % (2 * self.config.cp):
            self.errors.append(f"seq_len={self.config.seq_len} is not divisible by 2*cp={2 * self.config.cp}")
        if set(self.config.mesh_dims) - {"pp", "dp_shard", "cp", "ep", "tp"}:
            self.errors.append(f"unknown mesh dims {self.config.mesh_dims}")
        if len(set(self.config.mesh_dims)) != len(self.config.mesh_dims):
            self.errors.append("duplicate mesh dims")
        self.experts_per_rank = math.ceil(self.model.num_routed_experts / max(1, self.config.ep))

    @property
    def valid(self) -> bool:
        return not self.errors

    def require_valid(self) -> None:
        if self.errors:
            raise ValueError("invalid parallel plan: " + "; ".join(self.errors))

    # -- expert mapping --------------------------------------------------
    def expert_range(self, ep_rank: int) -> Tuple[int, int]:
        """Half-open global expert range owned by ``ep_rank``."""
        self.require_valid()
        per = self.model.num_routed_experts // self.config.ep
        start = ep_rank * per
        return start, start + per

    def ep_rank_of_expert(self, expert: int) -> int:
        per = self.model.num_routed_experts // self.config.ep
        return expert // per

    def shard_parameters(self, total_params: int) -> int:
        """Resident (sharded) parameters per rank in the ``parallelize_model`` layout.

        Experts are split over ``ep`` and FSDP-sharded over ``dp_shard * cp``;
        every other parameter is FSDP-sharded over all ``dp_shard * cp * ep``
        ranks; each pipeline stage holds ``1/pp`` of the layers.  Both paths
        therefore divide by the full world size.
        """
        c = self.config
        return int(total_params / (c.pp * c.dp_shard * c.cp * c.ep))

    def checkpoint_layers(self) -> List[int]:
        mode = self.config.activation_checkpointing
        n = self.model.num_hidden_layers
        if mode == "none":
            return []
        if mode == "full":
            return list(range(n))
        return sorted({i for i in self.config.checkpoint_layers if 0 <= i < n})

    def summary(self) -> str:
        lines = [
            f"world_size={self.config.world_size} mesh={self.config.mesh_dims}",
            f"  pp={self.config.pp} dp_shard={self.config.dp_shard} cp={self.config.cp} "
            f"ep={self.config.ep} tp={self.config.tp}",
            f"  experts/rank={self.model.num_routed_experts // self.config.ep}",
            f"  checkpointed layers={self.checkpoint_layers()}",
            f"  valid={self.valid}" + ("" if self.valid else f" errors={self.errors}"),
        ]
        return "\n".join(lines)


def build_plan(model_cfg: PrometheusConfig, par: ParallelConfig) -> ParallelPlan:
    plan = ParallelPlan(par, model_cfg)
    plan.require_valid()
    return plan


# --------------------------------------------------------------------------- #
# Device mesh / FSDP2
# --------------------------------------------------------------------------- #
def is_distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


@dataclass
class MockDeviceMesh:
    """Stand-in mesh so single-process code can query shapes identically."""

    shape: Tuple[int, ...]
    dim_names: Tuple[str, ...]

    def size(self, dim: Optional[str] = None) -> int:
        if dim is None:
            return math.prod(self.shape)
        return self.shape[self.dim_names.index(dim)]

    def __repr__(self) -> str:  # pragma: no cover
        return f"MockDeviceMesh(shape={self.shape}, dims={self.dim_names})"


def build_device_mesh(plan: ParallelPlan):
    shape = tuple(getattr(plan.config, d) for d in plan.config.mesh_dims)
    if not is_distributed():
        return MockDeviceMesh(shape=shape, dim_names=plan.config.mesh_dims)
    from torch.distributed.device_mesh import init_device_mesh

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    return init_device_mesh(device_type, shape, mesh_dim_names=plan.config.mesh_dims)


def apply_fsdp2(model: nn.Module, plan: ParallelPlan, mesh=None) -> nn.Module:
    """Shard each decoder block and the root with FSDP2 (``fully_shard``).

    No-op when no process group exists.  Returns the (possibly wrapped) model.
    """
    if not is_distributed():
        return model
    try:
        from torch.distributed.fsdp import fully_shard
    except Exception:  # pragma: no cover - older torch
        return model
    blocks = getattr(getattr(model, "model", model), "layers", None)
    if blocks is not None:
        for layer in blocks:
            fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


@dataclass
class ParallelState:
    """What ``parallelize_model`` did on this rank."""

    rank: int = 0
    world_size: int = 1
    dp_rank: int = 0
    dp_size: int = 1
    ep_rank: int = 0
    ep_size: int = 1
    ep_group: object = None
    cp_rank: int = 0
    cp_size: int = 1
    cp_group: object = None
    fsdp: bool = False

    @property
    def data_rank(self) -> int:
        """Index of this rank's data stream; the ``cp`` ranks of a group share it."""
        return self.dp_rank * self.ep_size + self.ep_rank

    @property
    def data_world(self) -> int:
        return self.dp_size * self.ep_size

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def parallelize_model(
    model: nn.Module,
    plan: ParallelPlan,
    device_type: Optional[str] = None,
    param_dtype: Optional[torch.dtype] = None,
) -> ParallelState:
    """FSDP2 x context x expert parallelism on a ``[dp_shard, cp, ep]`` mesh.

    * ``ep > 1``: rank ``(d, e)`` keeps experts ``[e*E/ep, (e+1)*E/ep)`` and every
      ``MoEBlock`` dispatches tokens with an all-to-all over the ``ep`` group.
    * ``cp > 1``: the ``cp`` ranks of a ``(dp, ep)`` cell hold slices of the
      same sequences (see :mod:`prometheus.training.context_parallel`); every
      attention layer all-gathers K/V over the ``cp`` group.
    * Routed experts are FSDP2-sharded over the ``dp_shard * cp`` sub-mesh
      (ranks that own the same expert slice); every other parameter
      (attention, router, shared experts, embeddings, head) is FSDP2-sharded
      over the whole world.  Each rank's loss is scaled so that FSDP's mean
      over the world equals the unsharded gradient
      (:func:`~prometheus.training.context_parallel.cp_scaled_loss`).
    * Expert gradients arrive summed over the ``ep`` peers that routed tokens
      to them; :func:`scale_expert_gradients` divides by ``ep`` so the update
      equals the single-process gradient of the global mean loss.

    Without a process group this is a no-op returning a single-rank state.
    Pipeline (pp) and tensor (tp) parallel degrees are planned by
    :class:`ParallelPlan` but not executed by this loop; they must be 1.
    """
    if not is_distributed():
        return ParallelState()
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    from ..model.moe import MoEBlock

    cfg = plan.config
    world = torch.distributed.get_world_size()
    if cfg.pp != 1 or cfg.tp != 1:
        raise NotImplementedError("the training loop executes dp_shard x cp x ep only; set pp=1 and tp=1")
    if cfg.dp_shard * cfg.cp * cfg.ep != world:
        raise ValueError(f"dp_shard*cp*ep = {cfg.dp_shard * cfg.cp * cfg.ep} but WORLD_SIZE = {world}")
    plan.require_valid()
    device_type = device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    # Rank = (d * cp + c) * ep + e in both meshes: the 3-D mesh provides the
    # dp / cp groups, the 2-D one the ep group and the expert FSDP sub-mesh
    # (all ranks holding the same expert slice).
    mesh3 = init_device_mesh(
        device_type, (cfg.dp_shard, cfg.cp, cfg.ep), mesh_dim_names=("dp_shard", "cp", "ep")
    )
    mesh = init_device_mesh(device_type, (cfg.dp_shard * cfg.cp, cfg.ep), mesh_dim_names=("dp_cp", "ep"))
    world_mesh = init_device_mesh(device_type, (world,), mesh_dim_names=("world",))
    ep_rank = mesh["ep"].get_local_rank()
    dp_rank = mesh3["dp_shard"].get_local_rank()
    cp_rank = mesh3["cp"].get_local_rank()
    ep_group = None
    cp_group = None
    decoder = model.model  # type: ignore[attr-defined]
    if cfg.cp > 1:
        cp_group = mesh3["cp"].get_group()
        for layer in decoder.layers:
            layer.self_attn.cp_group = cp_group
    if cfg.ep > 1:
        shard_experts_for_ep(model, plan, ep_rank)
        ep_group = mesh["ep"].get_group()
        for layer in decoder.layers:
            if isinstance(layer.mlp, MoEBlock):
                layer.mlp.ep_group = ep_group
    mp = None
    if param_dtype is not None and param_dtype != torch.float32:
        from torch.distributed.fsdp import MixedPrecisionPolicy

        # bf16 all-gathers and compute, fp32 master weights and reductions.
        mp = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
    kw = {"mp_policy": mp} if mp is not None else {}
    # Embedding and LM head are separate FSDP units so the (unsharded) root
    # does not keep 2 x vocab x hidden parameters gathered for the whole step.
    fully_shard(decoder.embed_tokens, mesh=world_mesh, **kw)
    for layer in decoder.layers:
        if cfg.ep > 1 and isinstance(layer.mlp, MoEBlock):
            fully_shard(layer.mlp.experts, mesh=mesh["dp_cp"], **kw)
        fully_shard(layer, mesh=world_mesh, **kw)
    head_kw = kw
    if mp is not None:  # keep logits / cross-entropy in fp32
        head_kw = {"mp_policy": MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32,
                                                      output_dtype=torch.float32)}
    fully_shard(model.lm_head, mesh=world_mesh, **head_kw)  # type: ignore[attr-defined]
    fully_shard(model, mesh=world_mesh, **kw)
    return ParallelState(
        rank=torch.distributed.get_rank(),
        world_size=world,
        dp_rank=dp_rank,
        dp_size=cfg.dp_shard,
        ep_rank=ep_rank,
        ep_size=cfg.ep,
        ep_group=ep_group,
        cp_rank=cp_rank,
        cp_size=cfg.cp,
        cp_group=cp_group,
        fsdp=True,
    )


def expert_parameters(model: nn.Module) -> List[nn.Parameter]:
    from ..model.moe import MoEBlock

    decoder = getattr(model, "model", model)
    out: List[nn.Parameter] = []
    for layer in decoder.layers:
        if isinstance(layer.mlp, MoEBlock):
            out.extend(layer.mlp.experts.parameters())
    return out


@torch.no_grad()
def scale_expert_gradients(model: nn.Module, state: ParallelState) -> None:
    """Divide expert-parallel expert gradients by ``ep`` (see ``parallelize_model``)."""
    if state.ep_size <= 1:
        return
    for p in expert_parameters(model):
        if p.grad is not None:
            p.grad.div_(state.ep_size)


@torch.no_grad()
def ep_aware_grad_norm(model: nn.Module, state: ParallelState):
    """Return a callable computing the true global L2 gradient norm.

    DTensor gradients are reduced over their own mesh (``full_tensor`` of the
    per-parameter norm); expert-parallel expert gradients additionally live in
    disjoint slices across the ``ep`` group, so their squared norms are summed
    with an all-reduce over that group.
    """
    ep_ids = {id(p) for p in expert_parameters(model)} if state.ep_size > 1 else set()

    def fn(params: Sequence[nn.Parameter]) -> torch.Tensor:
        regular = torch.zeros((), dtype=torch.float64)
        experts = torch.zeros((), dtype=torch.float64)
        for p in params:
            if p.grad is None:
                continue
            n = p.grad.float().norm(2)
            if hasattr(n, "full_tensor"):
                n = n.full_tensor()
            sq = n.detach().double().cpu() ** 2
            if id(p) in ep_ids:
                experts += sq
            else:
                regular += sq
        if ep_ids and state.ep_group is not None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            buf = experts.to(dev)
            torch.distributed.all_reduce(buf, group=state.ep_group)
            experts = buf.cpu()
        return (regular + experts).sqrt().float()

    return fn


def shard_experts_for_ep(model: nn.Module, plan: ParallelPlan, ep_rank: int) -> nn.Module:
    """Keep only the experts owned by ``ep_rank`` (in-place, returns model).

    The router still scores *all* experts; on a real EP run the missing experts'
    tokens are dispatched to their owner.  On one process this is how the tests
    check that per-rank expert memory matches ``E / ep`` exactly.
    """
    from ..model.moe import MoEBlock

    start, end = plan.expert_range(ep_rank)
    per = end - start
    for layer in model.model.layers:  # type: ignore[attr-defined]
        if not isinstance(layer.mlp, MoEBlock):
            continue
        experts = layer.mlp.experts
        gate_up = experts.gate_up_proj.data
        down = experts.down_proj.data
        new_gate_up = torch.cat(
            [gate_up[start:end], gate_up[experts.num_experts + start : experts.num_experts + end]], dim=0
        )
        experts.gate_up_proj = nn.Parameter(new_gate_up)
        experts.down_proj = nn.Parameter(down[start:end].clone())
        experts.num_experts = per
        experts.impl = "auto"
    model.ep_partition = (start, end)  # type: ignore[attr-defined]
    return model


def selective_checkpoint_modules(model: nn.Module, layer_ids: Sequence[int]) -> List[nn.Module]:
    layers = getattr(getattr(model, "model", model), "layers", [])
    return [layers[i] for i in layer_ids if i < len(layers)]


def enable_activation_checkpointing(model: nn.Module, plan: ParallelPlan) -> List[int]:
    """Apply the plan's checkpoint policy to a ``PrometheusForCausalLM``.

    ``none`` disables recomputation, ``full`` recomputes every block and
    ``selective`` recomputes only ``plan.checkpoint_layers()``.  Returns the
    recomputed layer ids actually present in the model.
    """
    decoder = getattr(model, "model", model)
    n = len(getattr(decoder, "layers", []))
    ids = [i for i in plan.checkpoint_layers() if i < n]
    decoder.gradient_checkpointing = bool(ids)
    decoder.checkpoint_layers = frozenset(ids) if plan.config.activation_checkpointing != "full" else None
    return ids


def init_distributed_from_env(backend: Optional[str] = None) -> Tuple[int, int]:
    """Initialise the default process group when launched by ``torchrun``.

    Returns ``(rank, world_size)``; ``(0, 1)`` without ``WORLD_SIZE`` > 1.
    """
    import os

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return 0, 1
    if not is_distributed():
        backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
        torch.distributed.init_process_group(backend=backend)
        if backend == "nccl":
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    return torch.distributed.get_rank(), torch.distributed.get_world_size()


@torch.no_grad()
def synchronized_balance_update(model: nn.Module, group=None) -> int:
    """Aux-loss-free bias update with expert loads summed over data-parallel ranks.

    Every rank must apply the *same* bias, otherwise routing (and therefore the
    gradients FSDP averages) diverges between replicas.  The per-expert token
    counts accumulated since the last update are all-reduced first, so each rank
    runs the identical deterministic update.  Returns the number of MoE layers
    updated.
    """
    from ..model.moe import MoEBlock

    decoder = getattr(model, "model", model)
    blocks = [layer.mlp for layer in decoder.layers if isinstance(layer.mlp, MoEBlock)]
    if is_distributed() and blocks:
        flat = torch.cat([b.gate.accum_counts for b in blocks])
        torch.distributed.all_reduce(flat, group=group)
        for b, chunk in zip(blocks, flat.split([blk.gate.num_experts for blk in blocks])):
            b.gate.accum_counts.copy_(chunk)
    for b in blocks:
        b.update_balance_bias()
    return len(blocks)


# --------------------------------------------------------------------------- #
# All-to-all dispatch arithmetic
# --------------------------------------------------------------------------- #
@dataclass
class DispatchMatrix:
    matrix: torch.Tensor  # [src_rank, dst_rank] token slots
    tokens: int
    top_k: int
    experts: int

    @property
    def total_slots(self) -> int:
        return int(self.matrix.sum().item())

    @property
    def conservation_ok(self) -> bool:
        return self.total_slots == self.tokens * self.top_k

    @property
    def imbalance(self) -> float:
        """max/mean of slots received per rank (1.0 = perfectly balanced)."""
        recv = self.matrix.sum(0).float()
        return float(recv.max() / recv.mean().clamp_min(1e-9))

    def per_expert_histogram(self, topk_indices: torch.Tensor) -> torch.Tensor:
        return torch.bincount(topk_indices.reshape(-1), minlength=self.experts)


def simulate_all_to_all(topk_indices: torch.Tensor, ep: int, num_experts: int) -> DispatchMatrix:
    """Count how many token slots each rank sends to each expert rank.

    ``topk_indices``: ``[tokens, top_k]`` global expert ids from the router.
    Every slot is assigned to ``expert // (E/ep)``.
    """
    if num_experts % ep:
        raise ValueError("num_experts must be divisible by ep")
    tokens, top_k = topk_indices.shape
    per = num_experts // ep
    dst = torch.div(topk_indices, per, rounding_mode="floor").reshape(-1)
    src = torch.zeros_like(dst)  # single-process simulation
    flat = src * ep + dst
    counts = torch.bincount(flat, minlength=ep * ep)
    matrix = counts.reshape(ep, ep)
    return DispatchMatrix(matrix=matrix, tokens=tokens, top_k=top_k, experts=num_experts)


# --------------------------------------------------------------------------- #
# Memory model
# --------------------------------------------------------------------------- #
def estimate_rank_memory(
    cfg: PrometheusConfig,
    plan: ParallelPlan,
    weight_bits: float = 16.0,
    optimizer_bits: float = 32.0,
    kv_bits: float = 8.0,
    batch: int = 1,
    seq_len: Optional[int] = None,
    master_bits: float = 32.0,
    rollout_kv: bool = False,
    loss_chunk_size: Optional[int] = None,
    dense_mask: bool = False,
) -> Dict[str, float]:
    """Per-rank GiB for the layout ``parallelize_model`` actually builds.

    * ``weights``/``grads``: fp32 master parameters and fp32-reduced gradients,
      sharded over the whole ``dp_shard * cp * ep`` world (per pipeline stage).
    * ``optimizer_muon``: one ``optimizer_bits`` momentum buffer per *matrix*
      parameter (attention, dense/shared/routed FFN); ``optimizer_adamw``: two
      buffers for embeddings, LM head, norms and router.
    * ``unsharded_peak``: FSDP2 all-gathers one unit at ``weight_bits`` and
      prefetches the next, so the peak is 2x the largest unit: a decoder layer
      (routed experts counted at 1/ep) or the separately wrapped embedding /
      LM head.
    * ``activations``: ~8 hidden-sized bf16 tensors per layer kept for
      backward with selective checkpointing (an estimate, not a measurement),
      for the ``seq / cp`` tokens a rank holds.
    * ``cp_kv``: with ``cp > 1`` every layer keeps the all-gathered bf16 K and
      V of the *full* sequence for backward: ``L * batch * seq * kv_dim * 4`` B.
    * ``logits``: fp32 logits + their gradient, ``rows * vocab * 8`` B, where
      rows = ``batch * seq / cp``, or ``loss_chunk_size`` with the fused
      chunked cross-entropy of ``LMHead``.
    * ``attn_mask``: only with ``dense_mask=True``: the fp32 additive mask
      ``[batch, 1, seq/cp, seq]`` the reference loop materialises for packed
      rows.  It is excluded by default because a production run at long
      context would build document masks inside the attention kernel
      (FlexAttention block masks), which this repository does not implement.
    * ``kv_cache``: only with ``rollout_kv=True`` (generation during RLVR).
    """
    seq_len = seq_len or plan.config.seq_len
    b = cfg.parameter_breakdown()
    total = cfg.total_parameters()
    pp, dp, ep, cp = plan.config.pp, plan.config.dp_shard, plan.config.ep, plan.config.cp
    world = pp * dp * cp * ep
    local_seq = seq_len / cp
    matrix = b["attention_total"] + b["dense_mlp_total"] + b["routed_experts_total"] + b["shared_experts_total"]
    vector_like = total - matrix

    weights = total / world * master_bits / 8 / GIB
    grads = total / world * master_bits / 8 / GIB
    muon_state = matrix / world * optimizer_bits / 8 / GIB
    adamw_state = 2 * vector_like / world * optimizer_bits / 8 / GIB

    n_layers = cfg.num_hidden_layers
    n_moe = max(1, n_layers - cfg.num_dense_layers)
    attn_layer = b["attention_total"] / n_layers
    moe_layer = attn_layer + (b["router_total"] + b["shared_experts_total"] + b["routed_experts_total"] / ep) / n_moe
    dense_layer = attn_layer + b["dense_mlp_total"] / max(1, cfg.num_dense_layers)
    largest_unit = max(moe_layer, dense_layer, b["embedding"], b["lm_head"])
    unsharded_peak = 2 * largest_unit * weight_bits / 8 / GIB

    act_bytes = (n_layers / pp) * batch * local_seq * cfg.hidden_size * 2 * 8 / GIB
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    cp_kv = (n_layers / pp) * batch * seq_len * kv_dim * 2 * 2 / GIB if cp > 1 else 0.0
    local_rows = batch * local_seq
    rows = local_rows if not loss_chunk_size else min(local_rows, loss_chunk_size)
    logits = rows * cfg.vocab_size * 4 * 2 / GIB
    mask = batch * local_seq * seq_len * 4 / GIB if dense_mask else 0.0
    kv = cfg.kv_cache_bytes(batch, seq_len, kv_bits=kv_bits) / GIB if rollout_kv else 0.0
    parts = {
        "weights_gib": weights,
        "grads_gib": grads,
        "optimizer_muon_gib": muon_state,
        "optimizer_adamw_gib": adamw_state,
        "unsharded_peak_gib": unsharded_peak,
        "activations_gib": act_bytes,
        "cp_kv_gib": cp_kv,
        "logits_gib": logits,
        "attn_mask_gib": mask,
        "kv_cache_gib": kv,
    }
    parts["total_gib"] = sum(parts.values())
    return parts


__all__ = [
    "ParallelConfig",
    "ParallelPlan",
    "build_plan",
    "build_device_mesh",
    "MockDeviceMesh",
    "apply_fsdp2",
    "ParallelState",
    "parallelize_model",
    "expert_parameters",
    "scale_expert_gradients",
    "ep_aware_grad_norm",
    "shard_experts_for_ep",
    "selective_checkpoint_modules",
    "enable_activation_checkpointing",
    "init_distributed_from_env",
    "synchronized_balance_update",
    "simulate_all_to_all",
    "DispatchMatrix",
    "estimate_rank_memory",
    "is_distributed",
]
