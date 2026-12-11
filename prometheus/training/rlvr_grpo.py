"""Group Relative Policy Optimisation (GRPO) with verifiable rewards.

GRPO removes the critic: for a prompt, sample ``G`` completions, score each with
the deterministic verifiers in :mod:`prometheus.training.verifiers`, and use the
*group-normalised* reward as the advantage::

    A_i = (r_i - mean(r)) / (std(r) + eps)

The policy loss is the PPO-clipped surrogate with a k3 KL penalty against a
frozen reference policy::

    ratio  = exp(logp - logp_old)
    L      = -min(ratio * A, clip(ratio, 1-c, 1+c) * A) + beta * KL
    KL_k3  = exp(ref - logp) - (ref - logp) - 1

Everything is computed per token with a completion mask, so prompts contribute
no gradient.  No reward model, no critic, no value head.
"""

from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class GRPOConfig:
    group_size: int = 8
    clip_ratio: float = 0.2
    kl_coeff: float = 0.04
    entropy_coeff: float = 0.0
    max_new_tokens: int = 48
    temperature: float = 1.0
    lr: float = 1e-4
    grad_clip: float = 1.0
    seed: int = 0
    advantage_eps: float = 1e-4


@dataclass
class Rollout:
    prompt: str
    completion_ids: List[int]
    completion: str
    reward: float
    components: Dict[str, float] = field(default_factory=dict)
    logprobs: Optional[torch.Tensor] = None


def decode_ids(ids: Sequence[int]) -> str:
    """Default byte-ish decoder: ids are treated as printable ASCII."""
    return "".join(chr(i) if 32 <= i < 127 else "\u00b7" for i in ids)


class Policy(Protocol):
    def sample(
        self, prompt_ids: torch.Tensor, n: int, temperature: float, max_new_tokens: int, seed: int
    ) -> List[List[int]]: ...

    def token_logprobs(self, prompt_ids: torch.Tensor, completion: Sequence[int]) -> torch.Tensor: ...

    def parameters(self) -> Iterable[torch.nn.Parameter]: ...

    def train(self) -> None: ...

    def eval(self) -> None: ...


class ModelPolicy:
    """Adapter from :class:`PrometheusForCausalLM` to the GRPO policy interface."""

    def __init__(self, model, decode: Callable[[Sequence[int]], str] = decode_ids, device: str = "cpu"):
        self.model = model
        self.decode = decode
        self.device = device

    def train(self) -> None:
        self.model.train()

    def eval(self) -> None:
        self.model.eval()

    def parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    @torch.no_grad()
    def sample(
        self, prompt_ids: torch.Tensor, n: int, temperature: float, max_new_tokens: int, seed: int
    ) -> List[List[int]]:
        out: List[List[int]] = []
        was_training = self.model.training
        self.model.eval()
        for i in range(n):
            ids = self.model.generate(
                prompt_ids.unsqueeze(0),
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=0,
                seed=seed + i,
            )[0]
            out.append(ids[len(prompt_ids) :].tolist())
        if was_training:
            self.model.train()
        return out

    def token_logprobs(self, prompt_ids: torch.Tensor, completion: Sequence[int]) -> torch.Tensor:
        """Log-probabilities of the completion tokens under the current policy."""
        if not completion:
            return torch.zeros(0)
        ids = torch.cat([prompt_ids, torch.tensor(list(completion), dtype=prompt_ids.dtype)])
        logits = self.model(ids.unsqueeze(0)).logits[0]
        # logits[t] predicts token t+1
        start = len(prompt_ids) - 1
        sel = logits[start : start + len(completion)]
        logp = F.log_softmax(sel.float(), dim=-1)
        return logp.gather(1, torch.tensor(list(completion)).unsqueeze(1)).squeeze(1)


class FrozenPolicy:
    """Deep-copied reference policy for the KL term."""

    def __init__(self, model) -> None:
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def token_logprobs(self, prompt_ids: torch.Tensor, completion: Sequence[int]) -> torch.Tensor:
        policy = ModelPolicy(self.model)
        return policy.token_logprobs(prompt_ids, completion)


# --------------------------------------------------------------------------- #
# Losses
# --------------------------------------------------------------------------- #
def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """``(r - mean) / (std + eps)`` within a group.  Zero-variance groups -> 0."""
    if rewards.numel() == 0:
        return rewards
    mean = rewards.mean()
    std = rewards.std(unbiased=False)
    adv = (rewards - mean) / (std + eps)
    if std < eps:
        adv = torch.zeros_like(rewards)
    return adv


def grpo_clip_loss(
    logprobs: torch.Tensor,  # [G, L] current policy
    old_logprobs: torch.Tensor,  # [G, L]
    ref_logprobs: Optional[torch.Tensor],  # [G, L]
    advantages: torch.Tensor,  # [G]
    mask: torch.Tensor,  # [G, L] 1 for completion tokens
    clip_ratio: float = 0.2,
    kl_coeff: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    log_ratio = logprobs - old_logprobs
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(1)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * adv
    surrogate = -torch.min(unclipped, clipped)

    kl = torch.zeros_like(logprobs)
    if ref_logprobs is not None and kl_coeff:
        # k3 estimator: always >= 0, low variance, unbiased in expectation.
        diff = ref_logprobs - logprobs
        kl = torch.exp(diff) - diff - 1.0
    per_token_loss = surrogate + kl_coeff * kl

    denom = mask.sum().clamp_min(1.0)
    loss = (per_token_loss * mask).sum() / denom
    with torch.no_grad():
        clipped_frac = ((ratio - 1.0).abs() > clip_ratio).float()
        stats = {
            "loss": float(loss.detach()),
            "kl": float(((kl * mask).sum() / denom).detach()) if kl_coeff else 0.0,
            "clip_fraction": float(((clipped_frac * mask).sum() / denom).detach()),
            "mean_ratio": float(((ratio * mask).sum() / denom).detach()),
            "tokens": float(mask.sum()),
        }
    return loss, stats


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #
class GRPOTrainer:
    """Sampling -> verification -> group advantages -> clipped policy update."""

    def __init__(
        self,
        policy: ModelPolicy,
        reward_fn: Callable[[str, str], object],
        cfg: Optional[GRPOConfig] = None,
        reference: Optional[FrozenPolicy] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
    ) -> None:
        self.policy = policy
        self.reward_fn = reward_fn
        self.cfg = cfg or GRPOConfig()
        self.reference = reference
        self.optimizer = optimizer or torch.optim.AdamW(policy.parameters(), lr=self.cfg.lr)
        self.step_count = 0
        self.history: List[Dict[str, float]] = []

    # -- rollout ---------------------------------------------------------
    def collect(self, prompts: Sequence[Tuple[torch.Tensor, str]]) -> List[Rollout]:
        rollouts: List[Rollout] = []
        for p_idx, (prompt_ids, prompt_text) in enumerate(prompts):
            completions = self.policy.sample(
                prompt_ids,
                self.cfg.group_size,
                self.cfg.temperature,
                self.cfg.max_new_tokens,
                seed=self.cfg.seed + 1000 * self.step_count + p_idx,
            )
            for comp in completions:
                text = self.policy.decode(comp)
                scored = self.reward_fn(prompt_text, text)
                if hasattr(scored, "total"):
                    reward = float(scored.total)  # type: ignore[union-attr]
                    comps = dict(getattr(scored, "components", {}))
                else:
                    reward = float(scored)  # type: ignore[arg-type]
                    comps = {}
                rollouts.append(
                    Rollout(
                        prompt=prompt_text,
                        completion_ids=comp,
                        completion=text,
                        reward=reward,
                        components=comps,
                    )
                )
        return rollouts

    # -- update ----------------------------------------------------------
    def step(self, prompts: Sequence[Tuple[torch.Tensor, str]]) -> Dict[str, float]:
        self.policy.train()
        rollouts = self.collect(prompts)
        g = self.cfg.group_size
        n_groups = max(1, len(rollouts) // g)

        all_logp, all_old, all_ref, all_adv, all_mask = [], [], [], [], []
        for r in rollouts:
            if not r.completion_ids:
                r.completion_ids = [0]
        # Pad to the longest completion of the *whole batch*: groups are stacked
        # together below, so a per-group length would break torch.stack.
        max_len = max(1, max(len(r.completion_ids) for r in rollouts))
        zero_variance = 0
        for gi in range(n_groups):
            group = rollouts[gi * g : (gi + 1) * g]
            prompt_ids, prompt_text = prompts[gi]
            rewards = torch.tensor([r.reward for r in group], dtype=torch.float32)
            adv = compute_group_advantages(rewards, self.cfg.advantage_eps)
            # identical rewards -> zero advantage -> no policy gradient from this prompt
            zero_variance += int(bool((adv == 0).all()))
            for j, r in enumerate(group):
                with torch.no_grad():
                    old = self.policy.token_logprobs(prompt_ids, r.completion_ids)
                new = self.policy.token_logprobs(prompt_ids, r.completion_ids)
                ref = (
                    self.reference.token_logprobs(prompt_ids, r.completion_ids)
                    if self.reference is not None
                    else torch.zeros_like(old)
                )
                mask = torch.zeros(max_len)
                mask[: len(r.completion_ids)] = 1.0
                pad = max_len - len(r.completion_ids)
                all_logp.append(F.pad(new, (0, pad)))
                all_old.append(F.pad(old, (0, pad)))
                all_ref.append(F.pad(ref, (0, pad)))
                all_adv.append(adv[j])
                all_mask.append(mask)

        logp = torch.stack(all_logp)
        old = torch.stack(all_old).detach()
        ref = torch.stack(all_ref).detach()
        adv = torch.stack(all_adv)
        mask = torch.stack(all_mask)

        loss, stats = grpo_clip_loss(
            logp, old, ref if self.reference is not None else None, adv, mask,
            clip_ratio=self.cfg.clip_ratio, kl_coeff=self.cfg.kl_coeff,
        )
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(list(self.policy.parameters()), self.cfg.grad_clip)
        self.optimizer.step()
        # Aux-loss-free MoE balancing uses the *inference* load from this batch.
        model = getattr(self.policy, "model", None)
        if model is not None and hasattr(model, "update_moe_balance"):
            model.update_moe_balance()

        rewards = torch.tensor([r.reward for r in rollouts])
        metrics = {
            "step": float(self.step_count),
            "mean_reward": float(rewards.mean()),
            "max_reward": float(rewards.max()),
            "min_reward": float(rewards.min()),
            "reward_std": float(rewards.std(unbiased=False)),
            "unique_completions": float(len({r.completion for r in rollouts})),
            "mean_completion_len": float(sum(len(r.completion_ids) for r in rollouts) / len(rollouts)),
            "grad_norm": float(grad_norm),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "zero_variance_groups": float(zero_variance),
            "zero_variance_fraction": zero_variance / n_groups,
            **stats,
        }
        self.step_count += 1
        self.history.append(metrics)
        return metrics

    def train(self, prompts: Sequence[Tuple[torch.Tensor, str]], steps: int) -> List[Dict[str, float]]:
        for _ in range(steps):
            self.step(prompts)
        return self.history


def summarize(history: Sequence[Dict[str, float]], window: int = 10) -> Dict[str, float]:
    """First-window vs last-window reward, for regression tests and reports."""
    if not history:
        return {}
    w = min(window, len(history))
    first = sum(h["mean_reward"] for h in history[:w]) / w
    last = sum(h["mean_reward"] for h in history[-w:]) / w
    return {
        "first_window_reward": first,
        "last_window_reward": last,
        "delta": last - first,
        "final_loss": history[-1]["loss"],
        "final_kl": history[-1]["kl"],
    }


__all__ = [
    "GRPOConfig",
    "Rollout",
    "Policy",
    "ModelPolicy",
    "FrozenPolicy",
    "GRPOTrainer",
    "compute_group_advantages",
    "grpo_clip_loss",
    "summarize",
    "decode_ids",
]
