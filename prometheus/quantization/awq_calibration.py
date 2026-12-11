"""Activation-aware weight quantisation (AWQ) calibration.

AWQ (Lin et al. 2023) observes that a small fraction of *input channels* carry
large activations, and quantisation error on those channels dominates the
output error.  Scaling those input columns up before quantisation (and the
activations down by the same factor) protects them::

    y = W x = (W diag(s)) (diag(s)^-1 x)
    s_c = mean|x_c| ** alpha,   alpha chosen by grid search to minimise
          || W x - Q(W diag(s)) diag(s)^-1 x ||^2  on calibration data.

``alpha = 0`` is always part of the grid (``s = 1``, plain round-to-nearest),
so the searched result can never be worse than RTN on the calibration batch.
That invariant is asserted in ``tests/test_quantization.py``.

The quantiser simulated here is exactly the Q4_0 / Q8_0 block format written by
:mod:`prometheus.quantization.quantize_gguf`, implemented in torch so the search
is vectorised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

QK = 32


def fake_quant_q4_0(w: torch.Tensor) -> torch.Tensor:
    """Torch twin of ggml Q4_0 (blocks of 32 along the input dimension)."""
    shape = w.shape
    b = w.reshape(-1, QK).float()
    idx = b.abs().argmax(dim=1, keepdim=True)
    max_signed = b.gather(1, idx)
    d = max_signed / -8.0
    inv = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
    q = torch.clamp(torch.trunc(b * inv + 8.5), 0, 15)
    d16 = d.half().float()  # scale is stored as fp16
    return ((q - 8.0) * d16).reshape(shape).to(w.dtype)


def fake_quant_q8_0(w: torch.Tensor) -> torch.Tensor:
    shape = w.shape
    b = w.reshape(-1, QK).float()
    d = b.abs().amax(dim=1, keepdim=True) / 127.0
    inv = torch.where(d > 0, 1.0 / torch.where(d > 0, d, torch.ones_like(d)), torch.zeros_like(d))
    q = torch.round(b * inv).clamp(-128, 127)
    return (q * d.half().float()).reshape(shape).to(w.dtype)


QUANTIZERS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "q4_0": fake_quant_q4_0,
    "q8_0": fake_quant_q8_0,
}


@dataclass
class AWQResult:
    name: str
    alpha: float
    scales: torch.Tensor  # [in_features]
    rtn_error: float
    awq_error: float
    grid: List[Tuple[float, float]] = field(default_factory=list)

    @property
    def improvement(self) -> float:
        """Relative output-MSE reduction vs round-to-nearest (0..1)."""
        if self.rtn_error <= 0:
            return 0.0
        return 1.0 - self.awq_error / self.rtn_error


def search_scales(
    weight: torch.Tensor,  # [out, in]
    activations: torch.Tensor,  # [N, in]
    quant: str = "q4_0",
    grid: Sequence[float] = tuple(i / 20 for i in range(21)),
    name: str = "linear",
) -> AWQResult:
    """Grid-search the AWQ exponent for one linear layer."""
    if weight.shape[1] != activations.shape[1]:
        raise ValueError("activation width must equal weight in_features")
    if weight.shape[1] % QK:
        raise ValueError(f"in_features must be a multiple of {QK}")
    qfn = QUANTIZERS[quant]
    w = weight.detach().float()
    x = activations.detach().float()
    ref = x @ w.t()
    act_mag = x.abs().mean(dim=0).clamp_min(1e-8)

    results: List[Tuple[float, float]] = []
    best = (float("inf"), 0.0, torch.ones_like(act_mag))
    rtn = float("nan")
    for alpha in grid:
        s = act_mag.pow(alpha)
        s = s / (s.max() * s.min()).sqrt()  # keep scales centred around 1
        wq = qfn(w * s.unsqueeze(0)) / s.unsqueeze(0)
        err = float(((x @ wq.t()) - ref).pow(2).mean())
        results.append((float(alpha), err))
        if alpha == 0.0:
            rtn = err
        if err < best[0]:
            best = (err, float(alpha), s)
    if rtn != rtn:  # alpha=0 not in grid -> compute RTN explicitly
        rtn = float(((x @ qfn(w).t()) - ref).pow(2).mean())
    return AWQResult(name=name, alpha=best[1], scales=best[2], rtn_error=rtn, awq_error=best[0], grid=results)


class ActivationCollector:
    """Forward hooks that keep a bounded sample of each Linear's inputs."""

    def __init__(self, model: nn.Module, max_rows: int = 512, include: Optional[Callable[[str], bool]] = None):
        self.max_rows = max_rows
        self.samples: Dict[str, List[torch.Tensor]] = {}
        self.handles = []
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear) and (include is None or include(name)):
                self.handles.append(module.register_forward_hook(self._hook(name)))

    def _hook(self, name: str):
        def fn(module, inputs, output):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float().cpu()
            buf = self.samples.setdefault(name, [])
            have = sum(t.shape[0] for t in buf)
            if have < self.max_rows:
                buf.append(x[: self.max_rows - have])

        return fn

    def tensors(self) -> Dict[str, torch.Tensor]:
        return {k: torch.cat(v, 0) for k, v in self.samples.items() if v}

    def remove(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()


def calibrate_model(
    model: nn.Module,
    batches: Iterable[torch.Tensor],
    quant: str = "q4_0",
    include: Optional[Callable[[str], bool]] = None,
    max_rows: int = 256,
) -> Dict[str, AWQResult]:
    """Run calibration batches and search AWQ scales for every Linear layer."""
    collector = ActivationCollector(model, max_rows=max_rows, include=include)
    model.eval()
    with torch.no_grad():
        for ids in batches:
            model(ids)
    acts = collector.tensors()
    collector.remove()
    modules = dict(model.named_modules())
    out: Dict[str, AWQResult] = {}
    for name, x in acts.items():
        lin = modules[name]
        if lin.in_features % QK:
            continue
        out[name] = search_scales(lin.weight, x, quant=quant, name=name)
    return out


@torch.no_grad()
def apply_scales(linear: nn.Linear, scales: torch.Tensor, quant: Optional[str] = "q4_0") -> torch.Tensor:
    """Quantise ``W diag(s)`` in place and return ``1/s`` to fold into the input.

    In a transformer block ``1/s`` is folded into the preceding RMSNorm weight
    (for q/k/v and gate/up) so inference cost is unchanged.
    """
    w = linear.weight.float() * scales.unsqueeze(0)
    if quant is not None:
        w = QUANTIZERS[quant](w)
    linear.weight.copy_(w.to(linear.weight.dtype))
    return 1.0 / scales


def report(results: Dict[str, AWQResult]) -> str:
    lines = [f"{'layer':48s}{'alpha':>7s}{'rtn_mse':>12s}{'awq_mse':>12s}{'gain':>8s}"]
    for name, r in results.items():
        lines.append(f"{name:48s}{r.alpha:7.2f}{r.rtn_error:12.3e}{r.awq_error:12.3e}{100 * r.improvement:7.1f}%")
    return "\n".join(lines)


__all__ = [
    "fake_quant_q4_0",
    "fake_quant_q8_0",
    "search_scales",
    "calibrate_model",
    "apply_scales",
    "ActivationCollector",
    "AWQResult",
    "report",
]
