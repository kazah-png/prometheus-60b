"""Context parallelism (CP): split one long sequence across ``cp`` ranks.

The layout follows the all-gather CP described in "The Llama 3 Herd of Models"
(Llama Team, 2024, section 3.3), not ring attention:

* The sequence is cut into ``2 * cp`` equal chunks and rank ``r`` keeps chunks
  ``r`` and ``2*cp - 1 - r``.  A causal mask makes late chunks far more
  expensive than early ones; pairing chunk ``r`` with its mirror gives every
  rank the same number of (query, key) pairs to within one chunk.
* Every layer computes Q/K/V for the local tokens only, applies RoPE with the
  tokens' *global* positions, then all-gathers K and V across the CP group
  (:func:`prometheus.model.attention.gather_sequence`).  With 4:1 GQA the
  gathered K and V are each 1/4 of the hidden size, so the extra traffic is
  ``2 * kv_dim * seq`` per layer, much less than the activations it saves.
* The attention mask is built here from global positions and packed-document
  ids, shape ``[B, 1, T/cp, T]``.  Keys arrive in rank-major order (rank 0's two
  chunks, then rank 1's, ...) instead of sequence order, which is harmless:
  softmax attention is invariant to permuting keys as long as the mask is
  permuted with them.
* Next-token targets are shifted *before* sharding, because a rank's tokens are
  not contiguous and the model cannot shift internally
  (``PrometheusForCausalLM.forward(..., labels_shifted=True)``).

Everything except the all-gather is pure index arithmetic, so it is unit-tested
on one process; ``tests/test_context_parallel.py`` checks gradient equality
against a single-process reference with 2-4 gloo ranks.
"""

from __future__ import annotations

from typing import Dict, List

import torch

IGNORE_INDEX = -100


def cp_shard_indices(seq_len: int, cp: int, rank: int, device=None) -> torch.Tensor:
    """Global token positions held by CP rank ``rank`` (ascending, length ``seq_len / cp``)."""
    if cp < 1 or not 0 <= rank < cp:
        raise ValueError(f"invalid cp rank {rank} for cp={cp}")
    if seq_len % (2 * cp):
        raise ValueError(f"seq_len={seq_len} must be divisible by 2*cp={2 * cp}")
    chunk = seq_len // (2 * cp)
    first = torch.arange(rank * chunk, (rank + 1) * chunk, device=device)
    mirror = 2 * cp - 1 - rank
    second = torch.arange(mirror * chunk, (mirror + 1) * chunk, device=device)
    return torch.cat([first, second])


def cp_key_order(seq_len: int, cp: int, device=None) -> torch.Tensor:
    """Global positions of the all-gathered keys (rank-major concatenation)."""
    return torch.cat([cp_shard_indices(seq_len, cp, r, device=device) for r in range(cp)])


def cp_causal_work(seq_len: int, cp: int) -> List[int]:
    """(query, key) pairs each rank evaluates under a plain causal mask.

    Used to check the load-balancing claim: the spread is at most one chunk's
    worth of pairs, whereas a contiguous split gives the last rank about
    ``2*cp - 1`` times the work of the first.
    """
    return [int((cp_shard_indices(seq_len, cp, r) + 1).sum()) for r in range(cp)]


def shift_targets(labels: torch.Tensor, ignore_index: int = IGNORE_INDEX) -> torch.Tensor:
    """``targets[:, t] = labels[:, t + 1]``; the last position has no target."""
    out = torch.full_like(labels, ignore_index)
    out[:, :-1] = labels[:, 1:]
    return out


def cp_attention_bias(
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    q_doc: torch.Tensor,
    k_doc: torch.Tensor,
    pad_id: int = -1,
) -> torch.Tensor:
    """Additive mask ``[B, 1, Tq, Tk]`` for packed rows under context parallelism.

    ``q_pos``/``k_pos``: ``[Tq]``/``[Tk]`` global positions; ``q_doc``/``k_doc``:
    ``[B, Tq]``/``[B, Tk]`` document ids (``pad_id`` for padding).  A key is
    visible when it is not in the future, belongs to the same document and is
    not padding.  A padding query sees only itself, mirroring
    :func:`prometheus.training.dataloader.block_diagonal_mask`, so no row is
    fully masked (softmax would return NaN and poison backward).
    """
    causal = k_pos[None, :] <= q_pos[:, None]  # [Tq, Tk]
    same_doc = q_doc[:, :, None] == k_doc[:, None, :]  # [B, Tq, Tk]
    keep = causal[None] & same_doc & (k_doc[:, None, :] != pad_id)
    pad_query = q_doc == pad_id
    self_key = k_pos[None, :] == q_pos[:, None]
    keep = keep | (pad_query[:, :, None] & self_key[None])
    bias = torch.zeros(keep.shape, dtype=torch.float32, device=keep.device)
    bias = bias.masked_fill(~keep, float("-inf"))
    return bias.unsqueeze(1)


def shard_batch_for_cp(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    doc_ids: torch.Tensor,
    cp: int,
    rank: int,
) -> Dict[str, torch.Tensor]:
    """This CP rank's slice of a packed batch.

    ``labels`` must already be masked (cross-document and padding targets set
    to ``-100``, see ``mask_cross_document_labels``); they are shifted here, so
    the returned ``labels`` go to the model with ``labels_shifted=True``.
    """
    b, t = input_ids.shape
    dev = input_ids.device
    idx = cp_shard_indices(t, cp, rank, device=dev)
    keys = cp_key_order(t, cp, device=dev)
    targets = shift_targets(labels)
    return {
        "input_ids": input_ids[:, idx],
        "labels": targets[:, idx],
        "position_ids": idx.unsqueeze(0).expand(b, -1).contiguous(),
        "attn_bias": cp_attention_bias(idx, keys, doc_ids[:, idx], doc_ids[:, keys]),
    }


def cp_scaled_loss(
    loss: torch.Tensor,
    z_loss: torch.Tensor,
    n_local: torch.Tensor,
    cp: int,
    group=None,
) -> torch.Tensor:
    """Per-rank objective whose FSDP-averaged gradient equals the unsharded one.

    ``loss`` is the model's local loss: mean cross-entropy over the ``n_local``
    valid targets of this rank plus the router z-loss (a mean over all local
    tokens).  For the CP group as a whole the reference objective is
    ``CE_sum / N + mean_c(z_c)``, with ``N = sum_c n_c``.  FSDP divides
    gradients by the world size, so each rank contributes ``cp`` times its
    share::

        L_r = cp * CE_sum_r / N + z_r

    so that ``sum_r L_r / cp`` is the group's loss.  ``N`` is all-reduced over
    the CP group; ranks with ``n_local == 0`` contribute only their z-loss.
    """
    n_group = n_local.detach().clone()
    if group is not None:
        torch.distributed.all_reduce(n_group, group=group)
    ce_sum = (loss - z_loss) * n_local.clamp_min(1)
    return cp * ce_sum / n_group.clamp_min(1) + z_loss


__all__ = [
    "IGNORE_INDEX",
    "cp_shard_indices",
    "cp_key_order",
    "cp_causal_work",
    "shift_targets",
    "cp_attention_bias",
    "shard_batch_for_cp",
    "cp_scaled_loss",
]
