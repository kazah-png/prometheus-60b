#!/usr/bin/env python3
"""Draw the README figures from data produced by this repository.

Every plotted number comes from one of three sources:

* ``docs/assets/data/training_runs.json``: real training runs executed by
  ``--collect`` (tiny-model pre-training, 2-4-process FSDP2 x EP runs, the
  router-balancing sweep and the GRPO toy task);
* ``docs/assets/data/runtime_measurements.json``: C++ runtime benchmarks
  written by ``scripts/collect_runtime_measurements.py``;
* exact accounting / the per-rank memory model (``PrometheusConfig``,
  ``estimate_rank_memory``), labelled *derived* where it is an estimate.

Usage::

    python scripts/make_figures.py --collect   # re-run the experiments (~3 min on a 6-core CPU)
    python scripts/make_figures.py             # redraw docs/assets/figures/*_{light,dark}.svg

Needs ``matplotlib`` (``pip install matplotlib``); nothing else in the repository
depends on it.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "docs" / "assets" / "data"
FIGS = ROOT / "docs" / "assets" / "figures"

THEMES = {
    "light": {
        "text": "#1F2328", "muted": "#59636E", "grid": "#D1D9E0", "line80": "#CF222E",
        "c": ["#0969DA", "#E8590C", "#1A7F37", "#8250DF", "#BF8700", "#57606A"],
    },
    "dark": {
        "text": "#E6EDF3", "muted": "#9198A1", "grid": "#3D444D", "line80": "#FF7B72",
        "c": ["#4493F8", "#FF8A3D", "#3FB950", "#AB7DF8", "#E3B341", "#9198A1"],
    },
}


# --------------------------------------------------------------------------- #
# Data collection (real runs)
# --------------------------------------------------------------------------- #
def _dist_worker(rank, world, dp, ep, dtype, ckpt, init_file, out_dir, q):  # pragma: no cover - subprocess
    try:
        sys.path.insert(0, str(ROOT))
        os.environ["WORLD_SIZE"], os.environ["RANK"] = str(world), str(rank)
        import torch

        torch.distributed.init_process_group(
            "gloo", init_method="file:///" + init_file.replace("\\", "/").lstrip("/"), rank=rank, world_size=world
        )
        from prometheus.training.pretrain import PretrainArgs, train

        hist = train(PretrainArgs(
            model_config="tiny", steps=12, seq_len=64, micro_batch_size=2, grad_accum_steps=2, warmup_steps=2,
            out_dir=out_dir, dp_shard=dp, ep=ep, quiet=True, synthetic_docs=128, dtype=dtype,
            activation_checkpointing=ckpt, checkpoint_layers=[1, 2],
            loss_chunk_size=24 if ckpt == "selective" else 0,
        ))
        q.put({"rank": rank, "losses": [h["loss"] for h in hist]})
        torch.distributed.destroy_process_group()
    except Exception:
        q.put({"rank": rank, "error": traceback.format_exc()})


def _run_distributed(dp: int, ep: int, dtype: str, ckpt: str) -> List[float]:
    import torch.multiprocessing as mp

    tmp = Path(tempfile.mkdtemp(prefix="prom_fig_"))
    world = dp * ep
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_dist_worker, args=(r, world, dp, ep, dtype, ckpt, str(tmp / "init"),
                                                    str(tmp / "run"), q)) for r in range(world)]
    for p in procs:
        p.start()
    res = [q.get(timeout=600) for _ in range(world)]
    for p in procs:
        p.join(60)
    shutil.rmtree(tmp, ignore_errors=True)
    errors = [r["error"] for r in res if "error" in r]
    if errors:
        raise RuntimeError("\n".join(errors))
    return sorted(res, key=lambda r: r["rank"])[0]["losses"]


def collect() -> Dict[str, object]:
    import math

    import torch

    from prometheus.model.config import PrometheusConfig, RopeConfig
    from prometheus.model.transformer import PrometheusForCausalLM
    from prometheus.training.pretrain import PretrainArgs, tiny_config, train
    from prometheus.training.rlvr_grpo import GRPOConfig, GRPOTrainer, ModelPolicy

    out: Dict[str, object] = {"note": "Real runs on CPU; produced by scripts/make_figures.py --collect."}
    tmp = Path(tempfile.mkdtemp(prefix="prom_fig_"))

    print("[collect] tiny pre-training (60 steps)", flush=True)
    hist = train(PretrainArgs(model_config="tiny", steps=60, seq_len=128, micro_batch_size=4, warmup_steps=5,
                              out_dir=str(tmp / "tiny"), quiet=True, synthetic_docs=512))
    out["pretrain_tiny"] = {"loss": [h["loss"] for h in hist], "uniform_baseline": math.log(512),
                            "params": sum(p.numel() for p in PrometheusForCausalLM(tiny_config()).parameters())}

    print("[collect] router balancing sweep (3 x 150 steps)", flush=True)
    sweep = {}
    for rate in (0.0, 1e-3, 1e-2):
        cfg = dataclasses.replace(tiny_config(), router_bias_update_rate=rate)
        h = train(PretrainArgs(model_config=cfg, steps=150, seq_len=64, micro_batch_size=4, warmup_steps=5,
                               out_dir=str(tmp / f"bal_{rate}"), quiet=True, synthetic_docs=512))
        sweep[str(rate)] = {"load_deviation": [x["load_deviation"] for x in h], "loss": [x["loss"] for x in h]}
    out["router_balance"] = sweep

    print("[collect] distributed runs (gloo, 2-4 processes)", flush=True)
    out["distributed"] = {
        "EP=2 (1x2), fp32": _run_distributed(1, 2, "float32", "none"),
        "FSDP2 bf16 (2x1)": _run_distributed(2, 1, "bfloat16", "none"),
        "2x2 + ckpt + chunked CE": _run_distributed(2, 2, "float32", "selective"),
    }

    print("[collect] GRPO toy task (40 steps)", flush=True)
    torch.manual_seed(0)
    lm = PrometheusConfig(
        vocab_size=16, hidden_size=64, num_hidden_layers=2, num_dense_layers=0, num_attention_heads=2,
        num_key_value_heads=1, head_dim=32, num_routed_experts=4, num_shared_experts=1, num_experts_per_tok=2,
        moe_intermediate_size=32, dense_intermediate_size=64, max_position_embeddings=64,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=64),
    )
    policy = ModelPolicy(PrometheusForCausalLM(lm), decode=lambda ids: "".join(chr(48 + i) for i in ids))

    def reward(prompt: str, completion: str) -> float:
        a, b = (int(x) for x in prompt.split("+"))
        return 1.0 if completion and ord(completion[0]) - 48 == (a + b) % 16 else 0.0

    trainer = GRPOTrainer(policy, reward, GRPOConfig(group_size=24, max_new_tokens=1, temperature=1.2, lr=3e-3,
                                                     seed=1, kl_coeff=0.0))
    prompts = [(torch.tensor([a, b]), f"{a}+{b}") for a, b in [(1, 2), (3, 4), (5, 1), (2, 2)]]
    out["grpo"] = {"mean_reward": [m["mean_reward"] for m in trainer.train(prompts, steps=40)]}
    shutil.rmtree(tmp, ignore_errors=True)
    return out


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def _setup(theme: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = THEMES[theme]
    plt.rcParams.update({
        "svg.fonttype": "none",  # keep text as text
        "svg.hashsalt": "prometheus-60b",  # deterministic clip-path ids: unchanged data -> unchanged SVG
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10.5,
        "text.color": t["text"], "axes.labelcolor": t["text"], "axes.edgecolor": t["grid"],
        "xtick.color": t["muted"], "ytick.color": t["muted"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.7,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "none", "axes.facecolor": "none", "savefig.facecolor": "none",
        "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.prop_cycle": matplotlib.cycler(color=t["c"]),
    })
    return plt, t


def _save(fig, name: str, theme: str) -> Path:
    FIGS.mkdir(parents=True, exist_ok=True)
    path = FIGS / f"{name}_{theme}.svg"
    fig.savefig(path, format="svg", bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _footer(fig, t, text: str) -> None:
    fig.text(0.01, -0.02, text, fontsize=8.5, color=t["muted"], ha="left", va="top")


def fig_parameters(theme: str) -> Path:
    from prometheus.model.config import PrometheusConfig

    plt, t = _setup(theme)
    cfg = PrometheusConfig.from_yaml(ROOT / "configs" / "prometheus_60b_a3_5b.yaml")
    b = cfg.parameter_breakdown()
    per_expert = 3 * cfg.hidden_size * cfg.moe_intermediate_size
    moe_layers = cfg.num_hidden_layers - cfg.num_dense_layers
    routed_active = cfg.num_experts_per_tok * per_expert * moe_layers
    comps = [  # (label, total, active)
        ("routed experts", b["routed_experts_total"], routed_active),
        ("attention", b["attention_total"], b["attention_total"]),
        ("embedding + LM head", b["embedding"] + b["lm_head"], 0),
        ("dense FFN", b["dense_mlp_total"], b["dense_mlp_total"]),
        ("shared experts", b["shared_experts_total"], b["shared_experts_total"]),
        ("router + norms", b["router_total"] + b["norms_total"] + b["final_norm"],
         b["router_total"] + b["norms_total"] + b["final_norm"]),
    ]
    total, active = cfg.total_parameters(), cfg.active_parameters()
    assert sum(c[1] for c in comps) == total and sum(c[2] for c in comps) == active
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 3.2), gridspec_kw={"height_ratios": [1, 1], "hspace": 0.9})
    for ax, idx, title, scale in ((axes[0], 1, f"Total parameters: {total / 1e9:.2f} B", total),
                                  (axes[1], 2, f"Active per token: {active / 1e9:.2f} B (non-embedding)", active)):
        left = 0.0
        for i, c in enumerate(comps):
            w = c[idx] / 1e9
            if w <= 0:
                continue
            ax.barh(0, w, left=left, color=t["c"][i], height=0.62, edgecolor="none")
            share = w / (scale / 1e9)
            if 0.06 < share <= 0.16:  # medium segment: value only, the legend names it
                ax.text(left + w / 2, 0, f"{w:.2f} B", ha="center", va="center", fontsize=9,
                        color="#FFFFFF", fontweight="bold")
            if share > 0.16:
                ax.text(left + w / 2, 0, f"{c[0]}\n{w:.2f} B", ha="center", va="center", fontsize=9,
                        color="#FFFFFF", fontweight="bold")
            left += w
        ax.set_xlim(0, scale / 1e9)
        ax.set_yticks([])
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left")
        ax.set_xlabel("billions of parameters")
    handles = [plt.Rectangle((0, 0), 1, 1, color=t["c"][i]) for i in range(len(comps))]
    fig.legend(handles, [c[0] for c in comps], loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.2), fontsize=9)
    fig.text(0.01, -0.22, "Exact accounting from configs/prometheus_60b_a3_5b.yaml "
             "(48 layers, 312 routed experts x 320, top-4, 2 shared).", fontsize=8.5, color=t["muted"],
             ha="left", va="top")
    return _save(fig, "parameters", theme)


def fig_training(theme: str, runs: Dict[str, object]) -> Path:
    plt, t = _setup(theme)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"wspace": 0.25})
    pt = runs["pretrain_tiny"]
    loss = pt["loss"]
    a.plot(range(1, len(loss) + 1), loss, color=t["c"][0], lw=2, label="training loss")
    a.axhline(pt["uniform_baseline"], color=t["muted"], lw=1, ls="--")
    a.text(len(loss), pt["uniform_baseline"] + 0.12, "ln(vocab) = uniform guess", ha="right", fontsize=8.5,
           color=t["muted"])
    a.set_title(f"Single process · tiny MoE ({pt['params'] / 1e6:.2f} M params)", loc="left")
    a.set_xlabel("optimizer step")
    a.set_ylabel("cross-entropy (nats)")
    a.set_ylim(0, max(loss) + 0.6)
    styles = [dict(lw=4.5, alpha=0.55), dict(lw=1.8, ls="--"), dict(lw=2)]
    for i, (name, curve) in enumerate(runs["distributed"].items()):
        b.plot(range(1, len(curve) + 1), curve, marker="o", ms=3.5, color=t["c"][i + 1], label=name, **styles[i])
    b.text(0.02, 0.04, "the first two runs overlap: EP and bf16 FSDP2\nfollow the same optimisation path",
           transform=b.transAxes, fontsize=8.5, color=t["muted"])
    b.set_title("Multi-process FSDP2 x EP (gloo, 2-4 ranks)", loc="left")
    b.set_xlabel("optimizer step")
    b.legend(fontsize=8.8, loc="upper right")
    _footer(fig, t, "Measured on CPU: python -m prometheus.training.pretrain / tests/test_distributed_multiproc.py "
                    "· learnable synthetic corpus.")
    return _save(fig, "training", theme)


def fig_balance(theme: str, runs: Dict[str, object]) -> Path:
    plt, t = _setup(theme)
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    labels = {"0.0": "γ = 0 (balancing off)", "0.001": "γ = 1e-3 (default)", "0.01": "γ = 1e-2"}
    colors = {"0.0": t["c"][5], "0.001": t["c"][0], "0.01": t["c"][1]}
    for key, run in runs["router_balance"].items():
        dev = run["load_deviation"]
        ax.plot(range(1, len(dev) + 1), dev, lw=2, color=colors[key], label=labels[key])
        ax.annotate(f"{dev[-1]:.3f}", (len(dev), dev[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=colors[key], fontweight="bold")
    ax.set_title("Auxiliary-loss-free router balancing", loc="left")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("expert-load deviation (L1)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, loc="upper left")
    _footer(fig, t, "Measured: tiny MoE, 8 experts, top-2, 150 steps. Final loss is identical across the three runs.")
    return _save(fig, "router_balance", theme)


def fig_grpo(theme: str, runs: Dict[str, object]) -> Path:
    plt, t = _setup(theme)
    r = runs["grpo"]["mean_reward"]
    k = 8
    ma = [sum(r[max(0, i - k + 1): i + 1]) / len(r[max(0, i - k + 1): i + 1]) for i in range(len(r))]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    ax.bar(range(1, len(r) + 1), r, color=t["c"][0], alpha=0.35, width=0.8, label="mean reward per step")
    ax.plot(range(1, len(r) + 1), ma, color=t["c"][1], lw=2.4, label=f"{k}-step moving average")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="x", visible=False)
    ax.set_title("GRPO with a verifiable reward", loc="left")
    ax.set_xlabel("GRPO step (G = 24 samples per prompt)")
    ax.set_ylabel("verifier reward")
    ax.legend(fontsize=9, loc="lower right")
    _footer(fig, t, "Measured: emit (a+b) mod 16; reward = 1 if the verifier accepts the answer. "
                    "No reward model, no critic.")
    return _save(fig, "grpo", theme)


def fig_memory(theme: str) -> Path:
    from prometheus.model.config import PrometheusConfig
    from prometheus.training.distributed import ParallelConfig, ParallelPlan, estimate_rank_memory

    plt, t = _setup(theme)
    cfg = PrometheusConfig.from_yaml(ROOT / "configs" / "prometheus_60b_a3_5b.yaml")
    meshes = [(1, 8), (2, 8), (4, 8), (8, 8)]
    parts = [("weights_gib", "fp32 weights"), ("grads_gib", "fp32 grads"),
             ("optimizer_muon_gib", "Muon + AdamW state"), ("activations_gib", "activations"),
             ("unsharded_peak_gib", "all-gather peak + logits")]
    rows = []
    for dp, ep in meshes:
        m = estimate_rank_memory(cfg, ParallelPlan(ParallelConfig(pp=1, dp_shard=dp, ep=ep), cfg), seq_len=8192,
                                 loss_chunk_size=2048)
        m["optimizer_muon_gib"] += m.pop("optimizer_adamw_gib")
        m["unsharded_peak_gib"] += m.pop("logits_gib") + m.pop("kv_cache_gib")
        rows.append(m)
    fig, ax = plt.subplots(figsize=(7.8, 3.8))
    x = range(len(meshes))
    bottom = [0.0] * len(meshes)
    for i, (key, label) in enumerate(parts):
        vals = [r[key] for r in rows]
        ax.bar(x, vals, bottom=bottom, color=t["c"][i], width=0.62, label=label, edgecolor="none")
        bottom = [b_ + v for b_, v in zip(bottom, vals)]
    for xi, total in zip(x, bottom):
        ax.text(xi, total + 2, f"{total:.0f} GiB", ha="center", fontsize=9.5, fontweight="bold")
    ax.axhline(80, color=t["line80"], lw=1.6, ls="--")
    ax.text(len(meshes) - 0.6, 75.5, "80 GB H100", color=t["line80"], fontsize=9, ha="right", va="top")
    ax.set_xticks(list(x), [f"{dp * ep} GPUs\n(dp {dp} × ep {ep})" for dp, ep in meshes])
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("GiB per GPU")
    ax.set_title("60B pre-training memory per GPU (derived)", loc="left")
    ax.legend(fontsize=8.6, loc="upper right")
    ax.set_ylim(0, max(bottom) * 1.15)
    _footer(fig, t, "Derived from estimate_rank_memory: seq 8,192, micro-batch 1, selective checkpointing, "
                    "chunked cross-entropy (2,048). Not measured on a cluster.")
    return _save(fig, "memory_per_gpu", theme)


def fig_context_parallel(theme: str) -> Path:
    """Per-GPU memory at long context with and without context parallelism (derived)."""
    from prometheus.model.config import PrometheusConfig
    from prometheus.training.distributed import ParallelConfig, ParallelPlan, estimate_rank_memory

    plt, t = _setup(theme)
    cfg = PrometheusConfig.from_yaml(ROOT / "configs" / "prometheus_60b_a3_5b.yaml")
    # (seq, dp, cp, ep)
    layouts = [(32768, 8, 1, 8), (32768, 4, 2, 8), (32768, 2, 4, 8),
               (262144, 1, 16, 8), (262144, 1, 32, 8)]
    parts = [("state", "weights + grads + optimizer"), ("activations_gib", "activations (seq / cp)"),
             ("cp_kv_gib", "all-gathered K/V (full seq)"), ("other", "all-gather peak + logits")]
    rows = []
    for seq, dp, cp, ep in layouts:
        m = estimate_rank_memory(cfg, ParallelPlan(ParallelConfig(pp=1, dp_shard=dp, cp=cp, ep=ep, seq_len=seq), cfg),
                                 loss_chunk_size=2048)
        m["state"] = m["weights_gib"] + m["grads_gib"] + m["optimizer_muon_gib"] + m["optimizer_adamw_gib"]
        m["other"] = m["unsharded_peak_gib"] + m["logits_gib"]
        rows.append(m)
    fig, ax = plt.subplots(figsize=(10.2, 3.9))
    x = range(len(layouts))
    bottom = [0.0] * len(layouts)
    colors = [t["c"][0], t["c"][3], t["c"][1], t["c"][5]]
    for i, (key, label) in enumerate(parts):
        vals = [r[key] for r in rows]
        ax.bar(x, vals, bottom=bottom, color=colors[i], width=0.62, label=label, edgecolor="none")
        bottom = [b_ + v for b_, v in zip(bottom, vals)]
    for xi, total in zip(x, bottom):
        ax.text(xi, total + 2, f"{total:.0f} GiB", ha="center", fontsize=9.5, fontweight="bold")
    ax.axhline(80, color=t["line80"], lw=1.6, ls="--")
    ax.text(2.45, 82, "80 GB H100", color=t["line80"], fontsize=9, ha="right", va="bottom")
    ax.axvline(2.5, color=t["muted"], lw=1.0, ls=":")
    ax.set_xticks(list(x), [f"{'32k' if s == 32768 else '262k'} · {dp * cp * ep} GPUs\ndp {dp} × cp {cp} × ep {ep}"
                            for s, dp, cp, ep in layouts], fontsize=8.6)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("GiB per GPU")
    ax.set_title("Context parallelism: 60B memory per GPU at long context (derived)", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], fontsize=8.6, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.set_ylim(0, max(bottom) * 1.15)
    _footer(fig, t, "Derived from estimate_rank_memory (micro-batch 1, selective checkpointing, chunked CE 2,048). "
                    "At 262k the gathered K/V does not shrink with cp.")
    return _save(fig, "context_parallel_memory", theme)


def fig_bandwidth(theme: str, rt: Dict[str, object]) -> Path:
    plt, t = _setup(theme)
    rows = [("CPU Q4_0 GEMV\n(AVX2, 12 threads)", rt["cpu_q4_0_gemv_gbps"], t["c"][5]),
            ("GPU Q4_0 GEMV\n(RTX 4060, NVRTC)", rt["gpu_q4_0_gemv_gbps"], t["c"][0]),
            ("Host→device\npinned", rt["h2d_pinned_gbps"], t["c"][1]),
            ("Host→device\npageable", rt["h2d_pageable_gbps"], t["c"][4])]
    fig, ax = plt.subplots(figsize=(7.8, 3.5))
    for i, (label, s, color) in enumerate(rows):
        ax.barh(i, s["median"], color=color, height=0.6, edgecolor="none")
        ax.plot([s["min"], s["max"]], [i, i], color=t["text"], lw=1.4)
        ax.plot([s["min"], s["min"]], [i - 0.12, i + 0.12], color=t["text"], lw=1.4)
        ax.plot([s["max"], s["max"]], [i - 0.12, i + 0.12], color=t["text"], lw=1.4)
        ax.text(s["max"] + 4, i, f"{s['median']:.1f} GB/s", va="center", fontsize=9.5, fontweight="bold")
    ax.axvline(272, color=t["muted"], lw=1.2, ls=":")
    ax.text(269, -0.42, "RTX 4060 spec\n272 GB/s", ha="right", va="top", fontsize=8.5, color=t["muted"])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 300)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("GB/s (bar = median, whiskers = min…max)")
    ax.set_title("Runtime bandwidth on the dev host", loc="left")
    _footer(fig, t, f"Measured: scripts/collect_runtime_measurements.py, {rt['repeats']} repeats, "
                    f"{rt['collected'][:10]} · i5-12400F + RTX 4060 8 GB.")
    return _save(fig, "runtime_bandwidth", theme)


def fig_cache(theme: str, rt: Dict[str, object]) -> Path:
    plt, t = _setup(theme)
    c = rt["expert_cache"]
    metrics = [("uploaded_mib", "PCIe uploads (MiB)", 1.0), ("evictions", "evictions", 1.0),
               ("hit_rate", "hit rate (%)", 100.0)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), gridspec_kw={"wspace": 0.35})
    budgets = (8, 32)
    for ax, (key, title, mult) in zip(axes, metrics):
        for j, admit in enumerate(("always", "second")):
            vals = [c[f"{mb}MiB/{admit}"][key] * mult for mb in budgets]
            xs = [k + (j - 0.5) * 0.36 for k in range(len(budgets))]
            ax.bar(xs, vals, width=0.34, color=t["c"][j], label=f"--admit {admit}", edgecolor="none")
            for xx, v in zip(xs, vals):
                ax.text(xx, v, f"{v:.0f}" if key != "hit_rate" else f"{v:.1f}", ha="center", va="bottom",
                        fontsize=8.6)
        ax.set_xticks(range(len(budgets)), [f"{mb} MiB cache" for mb in budgets])
        ax.set_title(title, loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.15)
    axes[0].legend(fontsize=8.8, loc="upper right")
    _footer(fig, t, "Measured (deterministic counters): debug model, 128 decode steps, --cuda-experts. "
                    "Logits are bit-identical under both policies.")
    return _save(fig, "expert_cache", theme)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", action="store_true", help="re-run the training experiments first")
    a = ap.parse_args(argv)
    DATA.mkdir(parents=True, exist_ok=True)
    runs_path = DATA / "training_runs.json"
    if a.collect or not runs_path.exists():
        runs_path.write_text(json.dumps(collect(), indent=1) + "\n", encoding="utf-8")
    runs = json.loads(runs_path.read_text(encoding="utf-8"))
    rt_path = DATA / "runtime_measurements.json"
    rt = json.loads(rt_path.read_text(encoding="utf-8")) if rt_path.exists() else None
    written = []
    for theme in THEMES:
        written += [fig_parameters(theme), fig_training(theme, runs), fig_balance(theme, runs),
                    fig_grpo(theme, runs), fig_memory(theme), fig_context_parallel(theme)]
        if rt is not None and "gpu_q4_0_gemv_gbps" in rt:
            written += [fig_bandwidth(theme, rt), fig_cache(theme, rt)]
    for p in written:
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
