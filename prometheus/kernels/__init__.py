"""Compute kernels for PROMETHEUS-60B.

* ``triton_moe_dispatch`` - grouped-GEMM MoE expert dispatch in Triton with a numerically
  equivalent pure-PyTorch fallback used when Triton/CUDA is unavailable.

Submodules are imported lazily (``from prometheus.kernels import <name>``) so that
importing the package never pulls in optional heavy dependencies.
"""

__all__ = ['triton_moe_dispatch']
