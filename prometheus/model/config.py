"""Architecture configuration and exact parameter accounting for PROMETHEUS-60B.

Every number in this file is derived, never asserted by hand: the accounting
functions walk the *same* architectural description that the ``torch.nn.Module``
in :mod:`prometheus.model.transformer` instantiates, so a mismatch between
config and reality is caught by ``prometheus.eval.parameter_audit`` in CI.

Design note (see ``docs/ARCHITECTURE.md``)
------------------------------------------
The literal dimension list in the project brief (48 layers, hidden 4096, 64
routed experts, ``moe_intermediate_size`` 2048, top-4) evaluates to
**80.03B total / 9.32B active** parameters.  That is a hard mathematical fact,
not an implementation detail, and no kernel can "fix" it.

To deliver a model that is *actually* ~60B total / ~3.5B active we keep the
structural core (48 layers, hidden 4096, 32 heads / 8 KV heads, head_dim 128,
top-4 routing, 2 shared experts, 14 336-wide dense layers for the first two
blocks) and move to a *fine-grained* expert layout: 312 routed experts of width
320.  That lands at 60.47B total and 3.51B active (non-embedding), inside the
required tolerance.  ``SPEC_LITERAL`` preserves the naive reading of the brief
so the discrepancy stays testable and documented.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

try:  # PyYAML is a declared dependency; import lazily so `import prometheus` is cheap.
    import yaml
except Exception:  # pragma: no cover
    yaml = None  # type: ignore[assignment]


AGENTIC_SPECIAL_TOKENS: Tuple[str, ...] = (
    "<|im_start|>",
    "<|im_end|>",
    "<" "think>",  # opening reasoning tag
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
)

#: Plain-text chat template used by the tokenizer-free reference harness.
CHAT_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{user}<|im_end|>\n"
    "<|im_start|>assistant\n"
)


@dataclass(frozen=True)
class RopeConfig:
    """Rotary position embedding / YaRN context-extension parameters."""

    theta: float = 1_000_000.0
    scaling: str = "yarn"  # "yarn" | "linear" | "none"
    factor: float = 8.0  # 32768 * 8 = 262144
    original_max_position_embeddings: int = 32_768
    beta_fast: float = 32.0
    beta_slow: float = 1.0
    truncate: bool = True
    #: YaRN temperature correction applied to attention logits.
    attention_factor: Optional[float] = None

    def __post_init__(self) -> None:
        if self.scaling not in ("yarn", "linear", "none"):
            raise ValueError(f"unknown rope scaling {self.scaling!r}")
        if self.factor <= 0:
            raise ValueError("rope factor must be > 0")
        if self.theta <= 0:
            raise ValueError("rope theta must be > 0")

    def resolved_attention_factor(self) -> float:
        if self.attention_factor is not None:
            return float(self.attention_factor)
        if self.scaling == "yarn":
            # YaRN temperature correction: mscale = 0.1*ln(factor) + 1.
            return float(0.1 * math.log(self.factor) + 1.0)
        return 1.0


@dataclass(frozen=True)
class PrometheusConfig:
    """Full architecture description.  Frozen so a config is hashable."""

    # --- vocabulary & width -------------------------------------------------
    vocab_size: int = 151_936
    hidden_size: int = 4_096

    # --- depth --------------------------------------------------------------
    num_hidden_layers: int = 48
    #: Number of leading blocks that use a dense FFN (routing stability).
    num_dense_layers: int = 2

    # --- attention ----------------------------------------------------------
    num_attention_heads: int = 32
    num_key_value_heads: int = 8  # 4:1 GQA
    head_dim: int = 128
    attention_bias: bool = False

    # --- mixture of experts -------------------------------------------------
    num_routed_experts: int = 312
    num_shared_experts: int = 2
    num_experts_per_tok: int = 4
    moe_intermediate_size: int = 320
    dense_intermediate_size: int = 14_336
    #: Sigmoid gate output is multiplied by this (DeepSeek-V3 uses 2.5).
    route_scale: float = 2.5
    #: "sigmoid" (aux-loss-free) or "softmax" routing scores.
    gate_fn: str = "sigmoid"
    #: Bias update rate gamma for the aux-loss-free balancing rule.
    router_bias_update_rate: float = 1e-3
    #: "proportional" (integral controller on the load EMA, default) or "sign"
    #: (DeepSeek-V3 eq. 14).  Proportional is stable for rates >= 1e-2; sign
    #: saturates and oscillates unless the rate is very small.
    router_bias_rule: str = "proportional"
    #: Coefficient of the (tiny) router z-loss.
    router_z_loss_coeff: float = 1e-4

    # --- positional ---------------------------------------------------------
    max_position_embeddings: int = 262_144
    rope: RopeConfig = field(default_factory=RopeConfig)

    # --- misc ---------------------------------------------------------------
    tie_word_embeddings: bool = False
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    use_cache: bool = True

    def __post_init__(self) -> None:
        if self.num_attention_heads * self.head_dim != self.hidden_size:
            raise ValueError(
                f"num_attention_heads*head_dim ({self.num_attention_heads * self.head_dim}) "
                f"!= hidden_size ({self.hidden_size})"
            )
        if self.hidden_size % self.num_key_value_heads:
            raise ValueError("hidden_size must be divisible by num_key_value_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.kv_dim > self.hidden_size:
            raise ValueError(
                f"GQA kv_dim ({self.kv_dim}) must not exceed hidden_size ({self.hidden_size})"
            )
        if not 0 < self.num_experts_per_tok <= self.num_routed_experts:
            raise ValueError("num_experts_per_tok out of range")
        if not 0 <= self.num_dense_layers < self.num_hidden_layers:
            raise ValueError("num_dense_layers must be in [0, num_hidden_layers)")
        if self.gate_fn not in ("sigmoid", "softmax"):
            raise ValueError(f"unknown gate_fn {self.gate_fn!r}")
        if self.router_bias_rule not in ("proportional", "sign"):
            raise ValueError(f"unknown router_bias_rule {self.router_bias_rule!r}")

    # ------------------------------------------------------------------ #
    # Derived shapes
    # ------------------------------------------------------------------ #
    @property
    def num_moe_layers(self) -> int:
        return self.num_hidden_layers - self.num_dense_layers

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    # ------------------------------------------------------------------ #
    # Exact parameter accounting (mirrors transformer.py module-by-module)
    # ------------------------------------------------------------------ #
    def attention_parameters(self) -> int:
        """q/k/v/o projections of one attention block (no biases by default)."""
        hidden, kv = self.hidden_size, self.kv_dim
        q = hidden * self.q_dim
        k = hidden * kv
        v = hidden * kv
        o = self.q_dim * hidden
        bias = (self.q_dim + 2 * kv + hidden) if self.attention_bias else 0
        return q + k + v + o + bias

    def dense_mlp_parameters(self) -> int:
        return 3 * self.hidden_size * self.dense_intermediate_size

    def expert_parameters(self) -> int:
        """One SwiGLU expert: gate (h->m), up (h->m), down (m->h)."""
        return 3 * self.hidden_size * self.moe_intermediate_size

    def router_parameters(self) -> int:
        # projection + aux-loss-free per-expert bias (updated from load stats,
        # never from gradients, but still a resident parameter).
        return self.hidden_size * self.num_routed_experts + self.num_routed_experts

    def norm_parameters(self) -> int:
        return 2 * self.hidden_size  # input + post-attention RMSNorm

    def embedding_parameters(self) -> int:
        return self.vocab_size * self.hidden_size

    def lm_head_parameters(self) -> int:
        return 0 if self.tie_word_embeddings else self.vocab_size * self.hidden_size

    def parameter_breakdown(self) -> Dict[str, int]:
        """Per-component parameter counts, exactly as instantiated by the model."""
        attn = self.attention_parameters()
        norm = self.norm_parameters()
        out = {
            "embedding": self.embedding_parameters(),
            "lm_head": self.lm_head_parameters(),
            "final_norm": self.hidden_size,
            "attention_total": attn * self.num_hidden_layers,
            "norms_total": norm * self.num_hidden_layers,
            "dense_mlp_total": self.dense_mlp_parameters() * self.num_dense_layers,
            "routed_experts_total": self.num_routed_experts * self.expert_parameters() * self.num_moe_layers,
            "shared_experts_total": self.num_shared_experts * self.expert_parameters() * self.num_moe_layers,
            "router_total": self.router_parameters() * self.num_moe_layers,
        }
        out["total"] = (
            out["embedding"]
            + out["lm_head"]
            + out["final_norm"]
            + out["attention_total"]
            + out["norms_total"]
            + out["dense_mlp_total"]
            + out["routed_experts_total"]
            + out["shared_experts_total"]
            + out["router_total"]
        )
        return out

    def active_parameter_breakdown(
        self, include_lm_head: bool = False, include_embedding: bool = False
    ) -> Dict[str, int]:
        """Parameters whose weights participate in one forward token.

        Routed experts are counted ``num_experts_per_tok`` times, shared experts
        always.  By convention (DeepSeek-V3, Qwen3-MoE) embeddings and the LM
        head are excluded from the headline "active" number because they are
        memory-bound lookups; both are reported separately.
        """
        attn = self.attention_parameters() * self.num_hidden_layers
        norm = self.norm_parameters() * self.num_hidden_layers + self.hidden_size
        dense = self.dense_mlp_parameters() * self.num_dense_layers
        routed = self.num_experts_per_tok * self.expert_parameters() * self.num_moe_layers
        shared = self.num_shared_experts * self.expert_parameters() * self.num_moe_layers
        router = self.router_parameters() * self.num_moe_layers
        out = {
            "attention": attn,
            "norms": norm,
            "dense_mlp": dense,
            "routed_experts_topk": routed,
            "shared_experts": shared,
            "router": router,
        }
        out["active_non_embedding"] = attn + norm + dense + routed + shared + router
        out["active_with_lm_head"] = out["active_non_embedding"] + (
            self.lm_head_parameters() if include_lm_head else 0
        )
        if include_embedding:
            out["active_with_embedding"] = out["active_non_embedding"] + self.embedding_parameters()
        return out

    def total_parameters(self) -> int:
        return self.parameter_breakdown()["total"]

    def active_parameters(self) -> int:
        return self.active_parameter_breakdown()["active_non_embedding"]

    def bytes_per_parameter(self, bits: float = 16.0) -> float:
        """Effective bytes/param for a mixed-precision deployment budget."""
        return bits / 8.0

    def kv_cache_bytes(self, batch: int, seq_len: int, kv_bits: float = 8.0) -> int:
        """KV-cache footprint: layers * 2 (K,V) * batch * seq * kv_heads * head_dim."""
        elements = (
            self.num_hidden_layers
            * 2
            * batch
            * seq_len
            * self.num_key_value_heads
            * self.head_dim
        )
        return int(math.ceil(elements * kv_bits / 8.0))

    # ------------------------------------------------------------------ #
    # Serialisation
    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_yaml(self, path: Union[str, Path]) -> None:
        if yaml is None:  # pragma: no cover
            raise RuntimeError("PyYAML is required to write configs")
        payload = {
            "model": {k: v for k, v in self.to_dict().items() if k != "rope"},
            "rope": self.to_dict()["rope"],
        }
        Path(path).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PrometheusConfig":
        """Accepts either a flat mapping or the ``{model, rope}`` document layout."""
        if "model" in payload and isinstance(payload["model"], Mapping):
            data: Dict[str, Any] = dict(payload["model"])
            rope_raw = payload.get("rope", {}) or {}
        else:
            data = {k: v for k, v in payload.items() if k != "rope"}
            rope_raw = payload.get("rope", {}) or {}
        data.pop("rope", None)
        if isinstance(rope_raw, Mapping) and rope_raw:
            data["rope"] = RopeConfig(**dict(rope_raw))
        else:
            data["rope"] = RopeConfig()
        unknown = set(data) - set(cls.__dataclass_fields__)  # type: ignore[attr-defined]
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)  # type: ignore[arg-type]

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "PrometheusConfig":
        if yaml is None:  # pragma: no cover
            raise RuntimeError("PyYAML is required to read configs")
        payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(payload)

    # Convenience -----------------------------------------------------------
    def with_(self, **changes: Any) -> "PrometheusConfig":
        return replace(self, **changes)

    def summary(self) -> str:
        b = self.parameter_breakdown()
        a = self.active_parameter_breakdown(include_lm_head=True)
        rows = [
            ("embedding (tied=False)", b["embedding"]),
            ("lm_head", b["lm_head"]),
            (f"attention ({self.num_hidden_layers}x)", b["attention_total"]),
            (f"dense MLP ({self.num_dense_layers}x)", b["dense_mlp_total"]),
            (f"routed experts ({self.num_routed_experts}x{self.num_moe_layers})", b["routed_experts_total"]),
            (f"shared experts ({self.num_shared_experts}x{self.num_moe_layers})", b["shared_experts_total"]),
            (f"routers ({self.num_moe_layers}x)", b["router_total"]),
            ("RMSNorm", b["norms_total"]),
        ]
        lines = [f"{'component':34s}{'params':>16s}{'share':>9s}"]
        for name, n in rows:
            lines.append(f"{name:34s}{n:>16,d}{100.0 * n / b['total']:>8.2f}%")
        lines.append(f"{'TOTAL':34s}{b['total']:>16,d}")
        lines.append(f"{'ACTIVE (non-embedding)':34s}{a['active_non_embedding']:>16,d}")
        lines.append(f"{'ACTIVE (incl. lm_head)':34s}{a['active_with_lm_head']:>16,d}")
        return "\n".join(lines)


#: The brief's architecture, digit for digit.  Preserved for the regression test
#: that proves the 80B/9.3B arithmetic.
SPEC_LITERAL = PrometheusConfig(
    num_routed_experts=64,
    moe_intermediate_size=2_048,
    num_hidden_layers=48,
    hidden_size=4_096,
    num_attention_heads=32,
    num_key_value_heads=8,
    head_dim=128,
    num_dense_layers=2,
    dense_intermediate_size=14_336,
    vocab_size=151_936,
)


def debug_config() -> PrometheusConfig:
    """~155M parameter config used for fast forward/backward/GRPO verification."""
    return PrometheusConfig(
        vocab_size=32_000,
        hidden_size=768,
        num_hidden_layers=12,
        num_dense_layers=2,
        num_attention_heads=6,
        num_key_value_heads=2,
        head_dim=128,
        num_routed_experts=12,
        num_shared_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=192,
        dense_intermediate_size=2_048,
        max_position_embeddings=4_096,
        rope=RopeConfig(
            theta=10_000.0,
            scaling="none",
            factor=1.0,
            original_max_position_embeddings=4_096,
        ),
    )


def load_config(path: Union[str, Path, PrometheusConfig, Mapping[str, Any], None]) -> PrometheusConfig:
    if path is None:
        return debug_config()
    if isinstance(path, PrometheusConfig):
        return path
    if isinstance(path, Mapping):
        return PrometheusConfig.from_dict(path)
    return PrometheusConfig.from_yaml(path)


if __name__ == "__main__":  # pragma: no cover
    cfg = PrometheusConfig()
    print(cfg.summary())
    print(json.dumps(cfg.active_parameter_breakdown(include_lm_head=True), indent=2))
