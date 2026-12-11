"""Parameter audit: config arithmetic vs the *instantiated* module tree.

Three independent counts are compared:

1. ``config``      — closed-form accounting in :mod:`prometheus.model.config`.
2. ``meta_model``  — the real ``PrometheusForCausalLM`` built on the ``meta``
   device (zero bytes of RAM) and summed with ``p.numel()``.
3. ``per_module``  — a second, deliberately naive walk that reconstructs each
   layer's tensor shapes from the config and sums them module by module.

If any two disagree the audit fails loudly.  This is the guard that stops the
repository from shipping a README claiming 60B while the code builds 80B.

Usage::

    python -m prometheus.eval.parameter_audit --config configs/prometheus_60b_a3_5b.yaml
    python -m prometheus.eval.parameter_audit --config ... --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from ..model.config import PrometheusConfig, load_config

GIB = 1024**3


@dataclass
class AuditResult:
    config: str
    total: int
    active_non_embedding: int
    active_with_lm_head: int
    breakdown: Dict[str, int]
    active_breakdown: Dict[str, int]
    live_total: Optional[int]
    independent_total: int
    memory_gib: Dict[str, float]
    kv_cache_gib: Dict[str, float]

    def as_dict(self) -> Dict[str, object]:
        return {
            "config": self.config,
            "total": self.total,
            "total_billions": self.total / 1e9,
            "active_non_embedding": self.active_non_embedding,
            "active_non_embedding_billions": self.active_non_embedding / 1e9,
            "active_with_lm_head": self.active_with_lm_head,
            "breakdown": self.breakdown,
            "active_breakdown": self.active_breakdown,
            "live_total": self.live_total,
            "independent_total": self.independent_total,
            "memory_gib": self.memory_gib,
            "kv_cache_gib": self.kv_cache_gib,
        }


def independent_module_count(cfg: PrometheusConfig) -> int:
    """Recompute the parameter count without touching config's helper methods.

    Mirrors ``nn.Linear(H, out, bias)`` weight shapes and expert-major tensors.
    """
    H = cfg.hidden_size
    total = 0
    # token embedding + (untied) LM head
    total += cfg.vocab_size * H
    total += cfg.vocab_size * H if not cfg.tie_word_embeddings else 0
    per_layer_attn = (
        H * (cfg.num_attention_heads * cfg.head_dim)
        + H * (cfg.num_key_value_heads * cfg.head_dim)
        + H * (cfg.num_key_value_heads * cfg.head_dim)
        + (cfg.num_attention_heads * cfg.head_dim) * H
    )
    if cfg.attention_bias:
        per_layer_attn += cfg.num_attention_heads * cfg.head_dim + 2 * cfg.num_key_value_heads * cfg.head_dim + H
    for layer in range(cfg.num_hidden_layers):
        total += per_layer_attn
        total += 2 * H  # two RMSNorms
        if layer < cfg.num_dense_layers:
            total += 3 * (H * cfg.dense_intermediate_size)
        else:
            total += cfg.num_routed_experts * 3 * (H * cfg.moe_intermediate_size)  # gate_up [2E,m,H]
            total += cfg.num_shared_experts * 3 * (H * cfg.moe_intermediate_size)
            total += H * cfg.num_routed_experts + cfg.num_routed_experts  # router + bias
    total += H  # final norm
    return total


def count_meta_model(cfg: PrometheusConfig) -> int:
    """Instantiate the true module tree on the meta device and count it."""
    from ..model.transformer import PrometheusForCausalLM

    with torch.device("meta"):
        model = PrometheusForCausalLM(cfg)
    n = sum(p.numel() for p in model.parameters())
    del model
    return int(n)


def memory_projection(cfg: PrometheusConfig) -> Dict[str, float]:
    total = cfg.total_parameters()
    return {
        "fp32": total * 4 / GIB,
        "bf16": total * 2 / GIB,
        "q8_0": total * (34 / 32) / GIB,  # 32 weights + 2-byte scale per block of 32
        "q4_0": total * (18 / 32) / GIB,  # 16 nibbles + 2-byte scale per block of 32
        "q3_k_m": total * (3.4375 / 8) / GIB,  # llama.cpp K-quant average
    }


def kv_projection(cfg: PrometheusConfig, seq_lens=(32768, 131072, 262144), batches=(1, 8)) -> Dict[str, float]:
    out = {}
    for b in batches:
        for s in seq_lens:
            for bits, tag in ((16.0, "f16"), (8.0, "q8_0")):
                out[f"kv/{tag}/b{b}/ctx{s//1024}k"] = cfg.kv_cache_bytes(b, s, kv_bits=bits) / GIB
    return out


def run_audit(
    cfg: PrometheusConfig,
    name: str = "config",
    live: bool = True,
    expect_total_b: Optional[float] = None,
    expect_active_b: Optional[float] = None,
    tol_total_b: float = 0.5,
    tol_active_b: float = 0.2,
) -> AuditResult:
    breakdown = cfg.parameter_breakdown()
    active = cfg.active_parameter_breakdown(include_lm_head=True)
    live_total = count_meta_model(cfg) if live else None
    indep = independent_module_count(cfg)

    if live_total is not None and live_total != breakdown["total"]:
        raise AssertionError(
            f"[{name}] live module tree = {live_total:,} but config accounting = {breakdown['total']:,}"
        )
    if indep != breakdown["total"]:
        raise AssertionError(
            f"[{name}] independent count = {indep:,} but config accounting = {breakdown['total']:,}"
        )
    if expect_total_b is not None:
        got = breakdown["total"] / 1e9
        if abs(got - expect_total_b) > tol_total_b:
            raise AssertionError(f"[{name}] total {got:.3f}B outside {expect_total_b}±{tol_total_b}B")
    if expect_active_b is not None:
        got = active["active_non_embedding"] / 1e9
        if abs(got - expect_active_b) > tol_active_b:
            raise AssertionError(
                f"[{name}] active {got:.3f}B outside {expect_active_b}±{tol_active_b}B"
            )
    return AuditResult(
        config=name,
        total=breakdown["total"],
        active_non_embedding=active["active_non_embedding"],
        active_with_lm_head=active["active_with_lm_head"],
        breakdown=breakdown,
        active_breakdown=active,
        live_total=live_total,
        independent_total=indep,
        memory_gib=memory_projection(cfg),
        kv_cache_gib=kv_projection(cfg),
    )


def format_report(res: AuditResult) -> str:
    b = res.breakdown
    rows = [
        ("embedding", b["embedding"]),
        ("lm_head (untied)", b["lm_head"]),
        ("attention q/k/v/o", b["attention_total"]),
        ("dense FFN (first layers)", b["dense_mlp_total"]),
        ("routed experts", b["routed_experts_total"]),
        ("shared experts", b["shared_experts_total"]),
        ("router (+balance bias)", b["router_total"]),
        ("RMSNorm", b["norms_total"] + b["final_norm"]),
    ]
    lines = [f"== parameter audit: {res.config} =="]
    lines.append(f"{'component':28s}{'params':>18s}{'% total':>9s}")
    for name, n in rows:
        lines.append(f"{name:28s}{n:>18,d}{100.0 * n / res.total:>8.2f}%")
    lines.append(f"{'TOTAL':28s}{res.total:>18,d}{100.0:>8.2f}%")
    lines.append("")
    lines.append(f"total                 : {res.total:,}  ({res.total / 1e9:.3f}B)")
    lines.append(
        f"active / token        : {res.active_non_embedding:,}  "
        f"({res.active_non_embedding / 1e9:.3f}B non-embedding)"
    )
    lines.append(
        f"active incl. lm_head  : {res.active_with_lm_head:,}  "
        f"({res.active_with_lm_head / 1e9:.3f}B)"
    )
    lines.append(f"live module tree      : {res.live_total if res.live_total is not None else 'skipped'}")
    lines.append(f"independent count     : {res.independent_total}")
    lines.append("")
    lines.append("weight memory (GiB): " + ", ".join(f"{k}={v:.1f}" for k, v in res.memory_gib.items()))
    lines.append("KV cache (GiB):")
    for k, v in res.kv_cache_gib.items():
        lines.append(f"  {k:26s}{v:8.2f}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PROMETHEUS-60B parameter audit")
    ap.add_argument("--config", default="configs/prometheus_60b_a3_5b.yaml")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--no-live", action="store_true", help="skip meta-device instantiation")
    ap.add_argument("--expect-total-b", type=float, default=None)
    ap.add_argument("--expect-active-b", type=float, default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    name = Path(args.config).stem
    res = run_audit(
        cfg,
        name=name,
        live=not args.no_live,
        expect_total_b=args.expect_total_b,
        expect_active_b=args.expect_active_b,
    )
    print(json.dumps(res.as_dict(), indent=2) if args.json else format_report(res))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
