"""Sparse Mixture-of-Experts block with aux-loss-free load balancing.

What is implemented, and why it is not the usual toy router:

* **Sigmoid gating + top-k on a bias-shifted score** (DeepSeek-V3 style).  The
  gate value returned to the model comes from the *unshifted* affinity, so the
  balancing bias can never leak gradient into expert outputs.
* **Aux loss-free balancing**: a per-expert scalar ``bias`` is updated from an
  exponential moving average of token load::

      b_e <- b_e - gamma * sign(load_ema_e - 1/E)

  Overloaded experts get a negative bias, hence are selected less often.  No
  auxiliary gradient term is added to the objective, so the LM loss stays clean.
* **Sequence-level router z-loss** (``coeff * E[logsumexp(logits)^2]``) which
  keeps bf16 logits from drifting at 262k context.  This is the only router term
  that touches the gradient, and it is ~1e-4 of the loss.
* **Dropless dispatch** with expert-sorted bucketing; a grouped-GEMM Triton
  kernel can be plugged in via ``impl="triton"``.
* A ``impl="dense"`` reference path computes *all* experts for *all* tokens so
  the sparse path can be validated against it in tests.

Parameter layout is expert-major and contiguous: ``[E, m, H]`` for gate/up and
``[E, H, m]`` for down.  That is exactly the layout the C++ runtime streams from
pinned host memory (``runtime_cpp/src/moe_offload.cpp``), so no repacking is
needed at export time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PrometheusConfig


@dataclass
class RouterOutput:
    topk_weights: torch.Tensor  # [T, k] float
    topk_indices: torch.Tensor  # [T, k] int64
    scores: torch.Tensor  # [T, E] float (unshifted affinity)
    logits: torch.Tensor  # [T, E] float
    counts: torch.Tensor  # [E] int64 token assignments
    z_loss: torch.Tensor  # scalar
    entropy: torch.Tensor  # scalar, mean routing entropy in nats


def _sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(x)


class MoEGate(nn.Module):
    """Router: ``logits = x @ W_g^T``; selection on ``sigmoid(logits) + bias``."""

    def __init__(self, cfg: PrometheusConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_experts = cfg.num_routed_experts
        self.top_k = cfg.num_experts_per_tok
        self.weight = nn.Parameter(torch.empty(self.num_experts, cfg.hidden_size))
        nn.init.normal_(self.weight, std=cfg.initializer_range)
        # Balancing bias: a real, resident parameter, but never receives grads.
        # Declared as a Parameter so it is counted by `parameters()` (and by the
        # parameter audit) while `requires_grad=False` keeps it out of the
        # optimizer's gradient path.
        self.balance_bias = nn.Parameter(torch.zeros(self.num_experts), requires_grad=False)
        self.register_buffer("load_ema", torch.full((self.num_experts,), 1.0 / self.num_experts))
        self.register_buffer("update_count", torch.zeros((), dtype=torch.long))
        self.register_buffer("accum_counts", torch.zeros(self.num_experts, dtype=torch.long))

    def forward(self, hidden_states: torch.Tensor, jitter: bool = False) -> RouterOutput:
        t = hidden_states.shape[0]
        logits = F.linear(hidden_states.float(), self.weight.float())
        if jitter and self.training:
            logits = logits + torch.randn_like(logits) * 1e-3
        if self.cfg.gate_fn == "sigmoid":
            scores = _sigmoid(logits)
        else:
            scores = torch.softmax(logits, dim=-1)
        shifted = scores + self.balance_bias.float()
        topk_weights, topk_indices = torch.topk(shifted, self.top_k, dim=-1)
        # Gate values must come from the *unshifted* scores.
        gate = scores.gather(1, topk_indices)
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
        topk_weights = gate * self.cfg.route_scale

        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts)
        if self.training:
            self.accum_counts += counts.detach()
        z_loss = torch.logsumexp(logits, dim=-1).pow(2).mean() * self.cfg.router_z_loss_coeff
        probs = torch.softmax(logits, dim=-1)
        entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum(-1).mean()
        return RouterOutput(
            topk_weights=topk_weights.to(hidden_states.dtype),
            topk_indices=topk_indices,
            scores=scores,
            logits=logits,
            counts=counts,
            z_loss=z_loss,
            entropy=entropy,
        )

    @torch.no_grad()
    def update_balance_bias(self, counts: torch.Tensor, beta: float = 0.9) -> None:
        """Aux-loss-free load balancing update (call every N optimizer steps)."""
        load = counts.float() / counts.sum().clamp_min(1)
        self.load_ema.mul_(beta).add_(load, alpha=1.0 - beta)
        target = 1.0 / self.num_experts
        err = self.load_ema - target
        # Overloaded experts (load > target) receive a negative bias -> picked
        # less.  The proportional rule is an integral controller on the load
        # EMA and converges; the sign rule is the literal DeepSeek-V3 update and
        # needs a ~1e-3 rate to avoid oscillating.
        # The proportional error is *relative* to the target load (E*load - 1),
        # so ``router_bias_update_rate`` has the same per-step scale as the
        # sign rule's step and does not shrink as the expert count grows.
        if self.cfg.router_bias_rule == "sign":
            delta = self.cfg.router_bias_update_rate * torch.sign(err)
        else:
            delta = self.cfg.router_bias_update_rate * (err / target)
        bias = self.balance_bias
        delta = delta.to(bias.dtype)
        if hasattr(bias, "device_mesh"):  # FSDP2-sharded DTensor outside forward
            from torch.distributed.tensor import distribute_tensor

            # every rank holds the identical (all-reduced) delta -> slice locally
            delta = distribute_tensor(delta, bias.device_mesh, bias.placements, src_data_rank=None)
        bias.sub_(delta)
        bias.clamp_(-1.0, 1.0)
        self.update_count += 1

    def load_deviation(self) -> float:
        """L1 distance between EMA load and the uniform distribution (0 = perfect)."""
        return float((self.load_ema - 1.0 / self.num_experts).abs().sum())


class ExpertMLP(nn.Module):
    """One SwiGLU expert.  Weights are views into the stacked expert tensors."""

    def __init__(self, hidden: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class StackedExperts(nn.Module):
    """All routed experts in three contiguous tensors (expert-major)."""

    def __init__(self, cfg: PrometheusConfig) -> None:
        super().__init__()
        self.num_experts = cfg.num_routed_experts
        self.hidden = cfg.hidden_size
        self.inter = cfg.moe_intermediate_size
        std = cfg.initializer_range
        self.gate_up_proj = nn.Parameter(torch.empty(2 * self.num_experts, self.inter, self.hidden))
        self.down_proj = nn.Parameter(torch.empty(self.num_experts, self.hidden, self.inter))
        nn.init.normal_(self.gate_up_proj, std=std)
        nn.init.normal_(self.down_proj, std=std)
        self.impl = "auto"

    # -- views -----------------------------------------------------------
    @property
    def gate_proj(self) -> torch.Tensor:
        return self.gate_up_proj[: self.num_experts]

    @property
    def up_proj(self) -> torch.Tensor:
        return self.gate_up_proj[self.num_experts :]

    def num_parameters(self) -> int:
        return self.gate_up_proj.numel() + self.down_proj.numel()

    # -- dispatch --------------------------------------------------------
    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Dropless MoE dispatch.  ``hidden_states``: ``[T, H]``."""
        if self.impl == "dense":
            return self._forward_dense(hidden_states, topk_indices, topk_weights)
        if self.impl == "triton":
            from ..kernels.triton_moe_dispatch import grouped_expert_forward

            return grouped_expert_forward(hidden_states, topk_indices, topk_weights, self)
        return self._forward_bucketed(hidden_states, topk_indices, topk_weights)

    def _forward_bucketed(
        self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        t, k = indices.shape
        flat_idx = indices.reshape(-1)  # [T*k] expert id per slot
        flat_w = weights.reshape(-1).to(x.dtype)  # [T*k] gate per slot
        out = torch.zeros_like(x)  # [T, H] accumulated over the k slots
        order = torch.argsort(flat_idx, stable=True)
        counts = torch.bincount(flat_idx, minlength=self.num_experts)
        offsets = torch.cumsum(counts, dim=0)
        gate_all, up_all, down_all = self.gate_proj, self.up_proj, self.down_proj
        start = 0
        for e in range(self.num_experts):
            n = int(counts[e].item())
            end = start + n
            if n:
                slots = order[start:end]  # positions into [T*k]
                rows = torch.div(slots, k, rounding_mode="floor")  # token row ids
                h = x.index_select(0, rows)
                g = torch.mm(h, gate_all[e].t())
                u = torch.mm(h, up_all[e].t())
                y = torch.mm(F.silu(g) * u, down_all[e].t())
                out.index_add_(0, rows, y * flat_w.index_select(0, slots).unsqueeze(-1))
            start = end
        return out

    def _forward_dense(
        self, x: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Reference dispatch: compute *every* expert, then apply the same gating.

        O(T * E * m * H) instead of O(T * k * m * H), so it is only used to
        validate the bucketed path in tests.
        """
        g = torch.einsum("th,emh->tme", x, self.gate_proj)
        u = torch.einsum("th,emh->tme", x, self.up_proj)
        y = torch.einsum("tme,ehm->teh", F.silu(g) * u, self.down_proj)  # [T, E, H]
        sel = y.gather(1, indices.unsqueeze(-1).expand(-1, -1, y.shape[-1]))
        return (sel * weights.unsqueeze(-1).to(x.dtype)).sum(dim=1)


# --------------------------------------------------------------------------- #
# Expert parallelism: token all-to-all dispatch
# --------------------------------------------------------------------------- #
class _AllToAll(torch.autograd.Function):
    """Differentiable ``all_to_all_single`` (backward is the transposed exchange)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, out_splits: List[int], in_splits: List[int], group) -> torch.Tensor:  # type: ignore[override]
        import torch.distributed as dist

        ctx.out_splits, ctx.in_splits, ctx.group = out_splits, in_splits, group
        out = x.new_empty((sum(out_splits),) + tuple(x.shape[1:]))
        dist.all_to_all_single(out, x.contiguous(), out_splits, in_splits, group=group)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):  # type: ignore[override]
        import torch.distributed as dist

        gin = grad.new_empty((sum(ctx.in_splits),) + tuple(grad.shape[1:]))
        dist.all_to_all_single(gin, grad.contiguous(), ctx.in_splits, ctx.out_splits, group=ctx.group)
        return gin, None, None, None


def expert_parallel_forward(
    experts: "StackedExperts",
    x: torch.Tensor,
    indices: torch.Tensor,
    weights: torch.Tensor,
    group,
) -> torch.Tensor:
    """Dropless expert-parallel MoE: route slots to the rank owning each expert.

    ``experts`` holds only this rank's contiguous slice of ``E / ep`` experts
    (see ``prometheus.training.distributed.shard_experts_for_ep``); ``indices``
    are *global* expert ids.  Steps: sort slots by expert (hence by owner rank),
    exchange counts, all-to-all the token rows and local expert ids, run the
    local experts, all-to-all the outputs back, then gate and scatter-add.
    Numerically identical to the single-process path (up to summation order).
    """
    import torch.distributed as dist

    ep = dist.get_world_size(group)
    per = experts.num_experts
    k = indices.shape[1]
    flat_idx = indices.reshape(-1)
    flat_w = weights.reshape(-1).to(x.dtype)
    order = torch.argsort(flat_idx, stable=True)  # expert-major => owner-rank-major
    sorted_ids = flat_idx.index_select(0, order)
    dst = torch.div(sorted_ids, per, rounding_mode="floor")
    send_counts = torch.bincount(dst, minlength=ep)
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    send_splits, recv_splits = send_counts.tolist(), recv_counts.tolist()

    rows = torch.div(order, k, rounding_mode="floor")
    send_x = x.index_select(0, rows)
    recv_x = _AllToAll.apply(send_x, recv_splits, send_splits, group)
    local_ids = (sorted_ids - dst * per).contiguous()
    recv_ids = local_ids.new_empty(sum(recv_splits))
    dist.all_to_all_single(recv_ids, local_ids, recv_splits, send_splits, group=group)

    ones = torch.ones(recv_ids.shape[0], 1, dtype=x.dtype, device=x.device)
    # Call the module (not a private method) so FSDP2's pre-forward hook
    # unshards the expert weights over the dp_shard mesh.
    y = experts(recv_x, recv_ids.unsqueeze(-1), ones)
    back = _AllToAll.apply(y, send_splits, recv_splits, group)
    out = torch.zeros_like(x)
    out.index_add_(0, rows, back * flat_w.index_select(0, order).unsqueeze(-1))
    return out


class SharedExperts(nn.Module):
    """``num_shared_experts`` always-on SwiGLU experts, fused into one MLP.

    A fused width-``s*m`` MLP has *exactly* the parameter count of ``s`` separate
    width-``m`` experts, but one GEMM instead of ``s`` tiny ones.
    """

    def __init__(self, cfg: PrometheusConfig) -> None:
        super().__init__()
        self.num_shared = cfg.num_shared_experts
        self.hidden = cfg.hidden_size
        self.inter = cfg.moe_intermediate_size * cfg.num_shared_experts
        self.gate_proj = nn.Linear(self.hidden, self.inter, bias=False)
        self.up_proj = nn.Linear(self.hidden, self.inter, bias=False)
        self.down_proj = nn.Linear(self.inter, self.hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEBlock(nn.Module):
    """Router + routed experts + shared experts."""

    def __init__(self, cfg: PrometheusConfig, layer_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.gate = MoEGate(cfg)
        self.experts = StackedExperts(cfg)
        self.shared_experts = SharedExperts(cfg) if cfg.num_shared_experts > 0 else None
        #: Process group of the expert-parallel dimension; set by
        #: ``prometheus.training.distributed.parallelize_model`` when ep > 1.
        self.ep_group = None

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        b, t, h = hidden_states.shape
        flat = hidden_states.reshape(-1, h)
        router = self.gate(flat)
        if self.ep_group is not None:
            routed = expert_parallel_forward(
                self.experts, flat, router.topk_indices, router.topk_weights, self.ep_group
            )
        else:
            routed = self.experts(flat, router.topk_indices, router.topk_weights)
        if self.shared_experts is not None:
            routed = routed + self.shared_experts(flat)
        aux = {
            "z_loss": router.z_loss,
            "router_entropy": router.entropy.detach(),
            "expert_counts": router.counts,
            "load_ema": self.gate.load_ema.detach().clone(),
            "topk_indices": router.topk_indices,
            "topk_weights": router.topk_weights,
        }
        return routed.view(b, t, h), aux

    @torch.no_grad()
    def update_balance_bias(self, beta: float = 0.9) -> None:
        """Apply the aux-loss-free update using counts accumulated since the last call."""
        if int(self.gate.accum_counts.sum().item()) == 0:
            return
        self.gate.update_balance_bias(self.gate.accum_counts, beta=beta)
        self.gate.accum_counts.zero_()

    def reset_load_statistics(self) -> None:
        self.gate.accum_counts.zero_()
        self.gate.load_ema.fill_(1.0 / self.gate.num_experts)


__all__ = [
    "MoEBlock",
    "MoEGate",
    "ExpertMLP",
    "StackedExperts",
    "SharedExperts",
    "RouterOutput",
    "expert_parallel_forward",
]
