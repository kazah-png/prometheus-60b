"""Muon + AdamW hybrid optimisation with a cosine schedule and warmup.

Muon (Jordan et al. 2024) orthogonalises the momentum-smoothed update with a
5-step Newton–Schulz iteration before applying it.  It is used for the 2-D/3-D
hidden weight matrices; embeddings, norms, the router and all non-matrix
parameters go to AdamW.  For 3-D parameters (the stacked ``[E, m, H]`` expert
tensors) the Newton–Schulz iteration runs **batched over the expert axis**, so a
step costs 312 tiny matrix iterations instead of 312 Python-level launches.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Newton–Schulz orthogonalisation
# --------------------------------------------------------------------------- #
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate ``U V^T`` for ``g = U S V^T``.

    ``g`` may be ``[m, n]`` or ``[B, m, n]`` (batched over experts).
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    orig_dtype = g.dtype
    x = g.float()
    transposed = x.shape[-2] > x.shape[-1]
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(orig_dtype)


def _orthogonalised_direction(update: torch.Tensor, steps: int) -> torch.Tensor:
    """Newton–Schulz direction that is exact under FSDP2 sharding.

    Newton–Schulz is *not* shard-local for a 2-D matrix (it needs ``X X^T`` of
    the whole matrix), so a sharded 2-D DTensor is gathered, orthogonalised and
    re-sliced; every rank computes the identical full result, so re-slicing
    needs no communication.  3-D expert stacks sharded on dim 0 keep whole
    experts per rank and the batched iteration is independent per expert, so
    they are processed locally without any gather.
    """
    try:
        from torch.distributed.tensor import DTensor, Shard, distribute_tensor
    except Exception:  # pragma: no cover - torch without DTensor
        return zeropower_via_newtonschulz5(update, steps=steps)
    if not isinstance(update, DTensor):
        return zeropower_via_newtonschulz5(update, steps=steps)
    placements = update.placements
    if update.dim() == 3 and all((not isinstance(pl, Shard)) or pl.dim == 0 for pl in placements):
        local = zeropower_via_newtonschulz5(update.to_local(), steps=steps)
        return DTensor.from_local(local, update.device_mesh, placements, shape=update.shape, stride=update.stride())
    full = zeropower_via_newtonschulz5(update.full_tensor(), steps=steps)
    return distribute_tensor(full, update.device_mesh, placements, src_data_rank=None)


def muon_update_scale(shape: torch.Size) -> float:
    """RMS-matching factor ``sqrt(max(1, rows/cols))`` applied to the update."""
    return math.sqrt(max(1.0, shape[-2] / shape[-1]))


# --------------------------------------------------------------------------- #
# Optimisers
# --------------------------------------------------------------------------- #
class Muon(torch.optim.Optimizer):
    """Momentum SGD + Newton–Schulz orthogonalised update."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.dim() not in (2, 3):
                    raise ValueError(f"Muon only supports 2-D/3-D params, got {tuple(p.shape)}")
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(group["momentum"]).add_(g)
                update = g.add(buf, alpha=group["momentum"]) if group["nesterov"] else buf.clone()
                direction = _orthogonalised_direction(update, steps=group["ns_steps"])
                if group["weight_decay"]:
                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                p.add_(direction, alpha=-group["lr"] * muon_update_scale(p.shape))
        return loss


class HybridMuonAdamW:
    """Two-optimizer facade with one ``step()`` / ``zero_grad()`` API.

    Owns the learning-rate schedule and global-norm gradient clipping too, so a
    training loop only calls ``zero_grad()`` / ``backward()`` / ``step()`` and a
    resume needs a single state dict.  ``last_grad_norm`` holds the pre-clip
    global norm of the most recent step (``grad_clip <= 0`` disables clipping).
    """

    def __init__(
        self,
        muon: Optional[Muon],
        adamw: torch.optim.AdamW,
        schedule: "CosineSchedule",
        grad_clip: float = 1.0,
    ) -> None:
        self.muon = muon
        self.adamw = adamw
        self.schedule = schedule
        self.grad_clip = grad_clip
        self.step_count = 0
        self.last_grad_norm = 0.0
        #: Optional ``fn(params) -> scalar tensor`` computing the global norm;
        #: expert-parallel runs install ``distributed.ep_aware_grad_norm``.
        self.grad_norm_fn: Optional[Callable[[Sequence[torch.nn.Parameter]], torch.Tensor]] = None

    def parameters(self) -> List[torch.nn.Parameter]:
        groups = list(self.adamw.param_groups)
        if self.muon is not None:
            groups += list(self.muon.param_groups)
        return [p for g in groups for p in g["params"]]

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.adamw.zero_grad(set_to_none=set_to_none)
        if self.muon is not None:
            self.muon.zero_grad(set_to_none=set_to_none)

    def step(self) -> float:
        params = [p for p in self.parameters() if p.grad is not None]
        norm = float(self.grad_norm_fn(params) if self.grad_norm_fn is not None else grad_norm(params))
        self.last_grad_norm = norm
        if self.grad_clip and self.grad_clip > 0 and norm > self.grad_clip:
            coef = self.grad_clip / (norm + 1e-6)
            for p in params:
                p.grad.detach().mul_(coef)
        lrs = self.schedule.at(self.step_count)
        for group in self.adamw.param_groups:
            group["lr"] = lrs["adamw_lr"]
        if self.muon is not None:
            for group in self.muon.param_groups:
                group["lr"] = lrs["muon_lr"]
            self.muon.step()
        self.adamw.step()
        self.step_count += 1
        return lrs["adamw_lr"]

    def state_dict(self) -> Dict[str, object]:
        return {
            "muon": self.muon.state_dict() if self.muon is not None else None,
            "adamw": self.adamw.state_dict(),
            "step_count": self.step_count,
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if self.muon is not None and state.get("muon") is not None:
            self.muon.load_state_dict(state["muon"])  # type: ignore[arg-type]
        self.adamw.load_state_dict(state["adamw"])  # type: ignore[arg-type]
        self.step_count = int(state.get("step_count", 0))  # type: ignore[arg-type]


@dataclass
class CosineSchedule:
    warmup_steps: int
    max_steps: int
    base_lr: float
    min_lr_ratio: float = 0.1
    muon_lr_scale: float = 1.0

    def at(self, step: int) -> Dict[str, float]:
        if step < self.warmup_steps:
            factor = (step + 1) / max(1, self.warmup_steps)
        else:
            progress = (step - self.warmup_steps) / max(1, self.max_steps - self.warmup_steps)
            progress = min(1.0, progress)
            factor = self.min_lr_ratio + (1 - self.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
        lr = self.base_lr * factor
        return {"adamw_lr": lr, "muon_lr": lr * self.muon_lr_scale, "factor": factor}


# --------------------------------------------------------------------------- #
# Parameter routing
# --------------------------------------------------------------------------- #
MUP_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ADAMW_KEYWORDS = ("embed_tokens", "lm_head", "norm", "gate.weight", "balance_bias", "bias")


def is_muon_param(name: str, p: torch.Tensor) -> bool:
    if not p.requires_grad or p.dim() not in (2, 3):
        return False
    if any(k in name for k in ADAMW_KEYWORDS):
        return False
    if p.dim() == 3:  # stacked expert tensors -> Muon, batched over E
        return True
    return any(t in name for t in MUP_TARGETS)


def split_parameters(model: nn.Module) -> Tuple[List[Tuple[str, nn.Parameter]], List[Tuple[str, nn.Parameter]]]:
    muon, adamw = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (muon if is_muon_param(name, p) else adamw).append((name, p))
    return muon, adamw


def build_optimizer(
    model: nn.Module,
    muon_lr: float = 0.02,
    adamw_lr: float = 3e-4,
    warmup_steps: int = 2000,
    max_steps: int = 300_000,
    weight_decay: float = 0.1,
    muon_weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    min_lr_ratio: float = 0.1,
    betas: Tuple[float, float] = (0.9, 0.95),
) -> HybridMuonAdamW:
    muon_params, adamw_params = split_parameters(model)
    muon = None
    if muon_params:
        muon = Muon([p for _, p in muon_params], lr=muon_lr, weight_decay=muon_weight_decay)
    adamw = torch.optim.AdamW(
        [p for _, p in adamw_params], lr=adamw_lr, betas=betas, eps=1e-8, weight_decay=weight_decay
    )
    schedule = CosineSchedule(
        warmup_steps=warmup_steps,
        max_steps=max_steps,
        base_lr=adamw_lr,
        min_lr_ratio=min_lr_ratio,
        muon_lr_scale=muon_lr / max(adamw_lr, 1e-12),
    )
    return HybridMuonAdamW(muon, adamw, schedule, grad_clip=grad_clip)


def grad_norm(parameters: Iterable[torch.nn.Parameter]) -> torch.Tensor:
    """Global L2 norm of the gradients (DTensor shards are reduced per mesh)."""
    norms = []
    for p in parameters:
        if p.grad is None:
            continue
        n = p.grad.detach().float().norm(2)
        if hasattr(n, "full_tensor"):  # FSDP2 DTensor -> reduce over its mesh
            n = n.full_tensor()
        norms.append(n.cpu())
    if not norms:
        return torch.zeros(())
    return torch.stack(norms).norm(2)


def clip_gradients(parameters: Iterable[torch.nn.Parameter], max_norm: float) -> torch.Tensor:
    params = [p for p in parameters if p.grad is not None]
    total = grad_norm(params)
    if total > max_norm:
        scale = max_norm / (total + 1e-6)
        for p in params:
            p.grad.detach().mul_(scale.to(p.grad.device))
    return total


__all__ = [
    "Muon",
    "HybridMuonAdamW",
    "CosineSchedule",
    "zeropower_via_newtonschulz5",
    "muon_update_scale",
    "build_optimizer",
    "split_parameters",
    "is_muon_param",
    "clip_gradients",
    "grad_norm",
]
