"""PROMETHEUS decoder-only transformer, written directly on top of PyTorch.

No ``transformers`` dependency: the module tree is the single source of truth for
the parameter audit, and every tensor's shape is asserted at construction time
against :class:`~prometheus.model.config.PrometheusConfig`.

Layout per block::

    x = x + Attn(RMSNorm(x))
    x = x + FFN(RMSNorm(x))     # dense SwiGLU for layer < num_dense_layers
                                # MoE (top-4 of 312 + 2 shared) afterwards

The model also exposes the agentic chat template rendering used by the Rust
orchestrator, and a deterministic generation loop that exercises the KV cache.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import GroupedQueryAttention, PagedKVCache, StaticKVCache
from .config import CHAT_TEMPLATE, PrometheusConfig
from .moe import MoEBlock
from .norm import RMSNorm
from .rope import RotaryEmbedding


@dataclass
class CausalLMOutput:
    logits: Optional[torch.Tensor] = None
    loss: Optional[torch.Tensor] = None
    z_loss: Optional[torch.Tensor] = None
    aux: Optional[Dict[str, torch.Tensor]] = None
    past_key_values: Optional[object] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None


def _chunk_ce_sum(hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = F.linear(hidden.float(), weight.float())
    return F.cross_entropy(logits, labels, ignore_index=-100, reduction="sum")


class LMHead(nn.Linear):
    """Untied output projection that can fuse the (chunked) cross-entropy.

    ``head(h)`` returns logits like ``nn.Linear``.  ``head(h, labels=y,
    chunk_size=c)`` returns the mean token loss without materialising the
    ``[N, vocab]`` logits: rows are processed ``c`` at a time and each chunk is
    recomputed in backward (activation checkpointing), so peak memory is
    ``c x vocab`` fp32 logits + gradient instead of ``N x vocab``.  For the 60B
    model at 8,192 tokens that is 9.3 GiB -> 2.3 GiB at c = 2,048, and 37 GiB ->
    the same 2.3 GiB at 32k tokens.

    Keeping this inside the module's ``forward`` matters under FSDP2: the
    weight is all-gathered once for the call (and again for backward) instead
    of being read as a sharded DTensor.
    """

    def forward(  # type: ignore[override]
        self, hidden: torch.Tensor, labels: Optional[torch.Tensor] = None, chunk_size: Optional[int] = None
    ) -> torch.Tensor:
        if labels is None:
            return F.linear(hidden, self.weight, self.bias)
        from torch.utils.checkpoint import checkpoint

        h = hidden.reshape(-1, hidden.shape[-1])
        y = labels.reshape(-1)
        step = int(chunk_size) if chunk_size else h.shape[0]
        total = h.new_zeros((), dtype=torch.float32)
        for start in range(0, h.shape[0], step):
            hs, ys = h[start : start + step], y[start : start + step]
            if torch.is_grad_enabled() and step < h.shape[0]:
                total = total + checkpoint(_chunk_ce_sum, hs, self.weight, ys, use_reentrant=False)
            else:
                total = total + _chunk_ce_sum(hs, self.weight, ys)
        count = (y != -100).sum().clamp_min(1)
        return total / count


class DenseMLP(nn.Module):
    """SwiGLU feed-forward network used by the first ``num_dense_layers`` blocks."""

    def __init__(self, cfg: PrometheusConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.dense_intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.dense_intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.dense_intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: PrometheusConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx >= cfg.num_dense_layers
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(cfg, layer_idx=layer_idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp: nn.Module = MoEBlock(cfg, layer_idx) if self.is_moe else DenseMLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: Optional[object] = None,
        attn_bias: Optional[torch.Tensor] = None,
        use_sdpa: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        residual = hidden_states
        h = self.input_layernorm(hidden_states)
        h = self.self_attn(h, cos, sin, cache=cache, attn_bias=attn_bias, use_sdpa=use_sdpa)
        hidden_states = residual + h

        residual = hidden_states
        h = self.post_attention_layernorm(hidden_states)
        if self.is_moe:
            h, aux = self.mlp(h)  # type: ignore[misc]
        else:
            h, aux = self.mlp(h), {}
        return residual + h, aux


class PrometheusModel(nn.Module):
    """The bare decoder stack (no LM head)."""

    def __init__(self, cfg: PrometheusConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary = RotaryEmbedding(cfg)
        self.gradient_checkpointing = False
        #: ``None`` = recompute every layer when checkpointing is on; otherwise
        #: only these layer indices (selective activation checkpointing, see
        #: ``prometheus.training.distributed.enable_activation_checkpointing``).
        self.checkpoint_layers: Optional[frozenset] = None

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[object] = None,
        attn_bias: Optional[torch.Tensor] = None,
        use_sdpa: bool = True,
        output_hidden_states: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[Tuple[torch.Tensor, ...]]]:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids / inputs_embeds")
        hidden = self.embed_tokens(input_ids) if input_ids is not None else inputs_embeds
        assert hidden is not None
        b, t, _ = hidden.shape
        if position_ids is None:
            past = cache.seq_len if cache is not None else 0
            position_ids = torch.arange(past, past + t, device=hidden.device).unsqueeze(0).expand(b, -1)
        if position_ids.shape[-1] != t:
            raise ValueError(f"position_ids length {position_ids.shape[-1]} != sequence length {t}")
        cos, sin = self.rotary(position_ids, dtype=torch.float32)

        aux_total: Dict[str, torch.Tensor] = {}
        all_hidden: List[torch.Tensor] | None = [] if output_hidden_states else None
        z_loss = hidden.new_zeros(())
        for idx, layer in enumerate(self.layers):
            if all_hidden is not None:
                all_hidden.append(hidden)
            recompute = self.gradient_checkpointing and self.training and cache is None
            if recompute and self.checkpoint_layers is not None:
                recompute = idx in self.checkpoint_layers
            if recompute:
                from torch.utils.checkpoint import checkpoint

                hidden, aux = checkpoint(
                    layer, hidden, cos, sin, None, attn_bias, use_sdpa, use_reentrant=False
                )
            else:
                hidden, aux = layer(hidden, cos, sin, cache=cache, attn_bias=attn_bias, use_sdpa=use_sdpa)
            if aux:
                z_loss = z_loss + aux["z_loss"]
                for key in ("router_entropy",):
                    aux_total[key] = aux_total.get(key, 0.0) + aux[key].float()
                aux_total["expert_counts"] = aux_total.get("expert_counts", 0) + aux["expert_counts"]
        hidden = self.norm(hidden)
        if all_hidden is not None:
            all_hidden.append(hidden)
        aux_total["z_loss"] = z_loss / max(1, len(self.layers))
        return hidden, aux_total, (tuple(all_hidden) if all_hidden is not None else None)


class PrometheusForCausalLM(nn.Module):
    """Full model: embeddings, decoder, untied LM head."""

    def __init__(self, cfg: PrometheusConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = PrometheusModel(cfg)
        self.lm_head = LMHead(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.apply(self._init_weights)
        # Scaled init for the residual-writing projections (GPT-2/LLaMA practice).
        scale = 1.0 / math.sqrt(2.0 * cfg.num_hidden_layers)
        for name, p in self.named_parameters():
            if name.endswith("o_proj.weight") or name.endswith("down_proj.weight"):
                p.data.mul_(scale)
        self.last_aux: Dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ #
    def _init_weights(self, module: nn.Module) -> None:
        std = self.cfg.initializer_range
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)

    # ------------------------------------------------------------------ #
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cache: Optional[object] = None,
        attn_bias: Optional[torch.Tensor] = None,
        use_sdpa: bool = True,
        output_hidden_states: bool = False,
        logits_to_keep: Optional[int] = None,
        loss_chunk_size: Optional[int] = None,
        labels_shifted: bool = False,
    ) -> CausalLMOutput:
        """``loss_chunk_size`` (with ``labels``): fused chunked cross-entropy;
        the returned ``logits`` is then ``None`` (they are never materialised).

        ``labels_shifted=True``: ``labels[:, t]`` is already the target of
        position ``t`` (no internal shift).  Context parallelism needs this,
        because a rank's tokens are not contiguous in the sequence."""
        hidden, aux, all_hidden = self.model(
            input_ids=input_ids,
            position_ids=position_ids,
            cache=cache,
            attn_bias=attn_bias,
            use_sdpa=use_sdpa,
            output_hidden_states=output_hidden_states,
        )
        z_loss = aux.get("z_loss")
        if labels is not None and loss_chunk_size and logits_to_keep is None:
            h_in, y = (hidden, labels) if labels_shifted else (hidden[:, :-1], labels[:, 1:])
            loss = self.lm_head(h_in, labels=y, chunk_size=loss_chunk_size)
            if z_loss is not None:
                loss = loss + z_loss
            self.last_aux = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in aux.items()}
            return CausalLMOutput(
                logits=None, loss=loss, z_loss=z_loss, aux=aux, past_key_values=cache, hidden_states=all_hidden
            )
        if logits_to_keep is not None:
            hidden_lm = hidden[:, -logits_to_keep:]
        else:
            hidden_lm = hidden
        logits = self.lm_head(hidden_lm.float())
        loss = None
        if labels is not None:
            if labels_shifted:
                shift_logits = logits
                shift_labels = labels if logits_to_keep is None else labels[:, -logits_to_keep:]
            else:
                shift_logits = logits[:, :-1] if logits_to_keep is None else logits
                shift_labels = labels[:, 1:] if logits_to_keep is None else labels[:, -logits_to_keep:]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            if z_loss is not None:
                loss = loss + z_loss
        self.last_aux = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in aux.items()}
        return CausalLMOutput(
            logits=logits, loss=loss, z_loss=z_loss, aux=aux, past_key_values=cache, hidden_states=all_hidden
        )

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: Optional[int] = None,
        cache_cls: str = "static",
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        """Deterministic-compatible sampling loop using a KV cache.

        ``temperature=0`` is greedy.  The RNG is a local ``torch.Generator`` so a
        seed gives reproducible agent rollouts (needed by GRPO).
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, seq]")
        b, prompt_len = input_ids.shape
        max_len = prompt_len + max_new_tokens
        cache: object
        if cache_cls == "paged":
            page = 16
            cache = PagedKVCache(self.cfg, b, max_len + (-max_len % page) + page, page_size=page, device=input_ids.device, dtype=torch.float32)
        else:
            cache = StaticKVCache(self.cfg, b, max_len, device=input_ids.device, dtype=torch.float32)
        gen = torch.Generator(device=input_ids.device)
        if seed is not None:
            gen.manual_seed(seed)

        out = input_ids
        logits = self.forward(input_ids, cache=cache, logits_to_keep=1).logits[:, -1]
        for step in range(max_new_tokens):
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled = logits / max(temperature, 1e-5)
                if top_k > 0:
                    k = min(top_k, scaled.shape[-1])
                    thresh = torch.topk(scaled, k, dim=-1).values[:, -1:]
                    scaled = scaled.masked_fill(scaled < thresh, float("-inf"))
                probs = torch.softmax(scaled, dim=-1)
                if top_p < 1.0:
                    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
                    cumulative = sorted_probs.cumsum(dim=-1)
                    mask = cumulative - sorted_probs > top_p
                    sorted_probs = sorted_probs.masked_fill(mask, 0.0)
                    sorted_probs = sorted_probs / sorted_probs.sum(-1, keepdim=True).clamp_min(1e-12)
                    choice = torch.multinomial(sorted_probs, 1, generator=gen)
                    next_token = sorted_idx.gather(-1, choice)
                else:
                    next_token = torch.multinomial(probs, 1, generator=gen)
            out = torch.cat([out, next_token], dim=-1)
            if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                break
            if out.shape[-1] >= max_len:
                break
            logits = self.forward(next_token, cache=cache, logits_to_keep=1).logits[:, -1]
        return out

    # ------------------------------------------------------------------ #
    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if (p.requires_grad or not trainable_only))

    def parameter_audit(self) -> Dict[str, int]:
        """Compare the live module tree against the analytic accounting."""
        actual = self.num_parameters()
        analytic = self.cfg.total_parameters()
        if actual != analytic:
            raise AssertionError(
                f"parameter mismatch: module tree has {actual:,} but config accounting says {analytic:,} "
                f"(delta {actual - analytic:+,})"
            )
        per_layer = []
        for i, layer in enumerate(self.model.layers):
            per_layer.append(sum(p.numel() for p in layer.parameters()))
        return {
            "total": actual,
            "active_non_embedding": self.cfg.active_parameters(),
            "per_layer_min": min(per_layer),
            "per_layer_max": max(per_layer),
            "embedding": self.model.embed_tokens.weight.numel(),
            "lm_head": self.lm_head.weight.numel(),
        }

    def chat_prompt(self, system: str, user: str) -> str:
        return CHAT_TEMPLATE.format(system=system, user=user)

    def update_moe_balance(self) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, MoEBlock):
                layer.mlp.update_balance_bias()

    def moe_layers(self) -> List[MoEBlock]:
        return [layer.mlp for layer in self.model.layers if isinstance(layer.mlp, MoEBlock)]

    @classmethod
    def from_config(cls, cfg: PrometheusConfig) -> "PrometheusForCausalLM":
        return cls(cfg)


def count_parameters_by_module(model: nn.Module) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name, p in model.named_parameters():
        top = name.split(".")[0]
        if name.startswith("model.layers."):
            parts = name.split(".")
            idx = int(parts[2])
            kind = "moe" if "mlp.gate" in name or "experts" in name or "shared_experts" in name else "dense"
            key = f"layer{idx}:{kind}"
            out[key] = out.get(key, 0) + p.numel()
        else:
            out[top] = out.get(top, 0) + p.numel()
    return out


__all__ = [
    "PrometheusForCausalLM",
    "PrometheusModel",
    "DecoderLayer",
    "DenseMLP",
    "CausalLMOutput",
    "count_parameters_by_module",
]
