"""Root-mean-square layer normalisation (Llama/DeepSeek/Qwen family).

Implemented from scratch (no ``transformers`` dependency) with the numeric
details that matter at 262k context and bf16:

* reductions are accumulated in float32 regardless of the input dtype,
* the weight is stored in the input dtype but applied in float32,
* ``unit_offset=True`` gives the Gemma-style ``(1 + w)`` parameterisation, which
  keeps the identity function reachable at initialisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5, unit_offset: bool = False) -> torch.Tensor:
    """Reference RMSNorm.

    ``x``: ``[..., hidden]``.  ``weight``: ``[hidden]``.
    Computed as ``x * rsqrt(mean(x^2) + eps) * (1 + w)`` when ``unit_offset``.
    """
    in_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    xf = xf * torch.rsqrt(var + eps)
    w = weight.float()
    if unit_offset:
        w = 1.0 + w
    return (xf * w).to(in_dtype)


class RMSNorm(nn.Module):
    """Drop-in ``nn.Module`` wrapper with a fused-ish eager path.

    On CUDA we still use eager ops: ``torch.compile`` fuses the whole thing, and
    keeping the reference path readable matters more than 3 microseconds here.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-5, unit_offset: bool = False) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.unit_offset = unit_offset
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps, self.unit_offset)

    def extra_repr(self) -> str:
        return f"hidden_size={self.hidden_size}, eps={self.eps}, unit_offset={self.unit_offset}"


class SwiGLU(nn.Module):
    """SwiGLU activation used inside every expert and dense FFN.

    Split out so the C++ runtime and the Triton kernels have a single reference
    definition: ``silu(gate) * up``, with ``silu(x) = x * sigmoid(x)``.
    """

    @staticmethod
    def forward(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return F.silu(gate) * up


__all__ = ["RMSNorm", "rms_norm", "SwiGLU"]
