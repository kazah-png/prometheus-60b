"""Training stack for PROMETHEUS-60B.

* ``distributed`` - FSDP2 + expert-parallel device-mesh planning, activation checkpointing, train step.
* ``dataloader``  - memory-mapped token corpus, document packing, block-diagonal masks.
* ``optimizer``   - Muon (Newton-Schulz orthogonalised momentum) / AdamW hybrid + cosine schedule.
* ``verifiers``   - deterministic reward verifiers (compilers, test runners, Lean, format checks).
* ``rlvr_grpo``   - Group Relative Policy Optimisation with verifiable rewards.

Submodules are imported lazily (``from prometheus.training import <name>``) so that
importing the package never pulls in optional heavy dependencies.
"""

__all__ = ['distributed', 'dataloader', 'optimizer', 'verifiers', 'rlvr_grpo']
