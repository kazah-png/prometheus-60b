#!/usr/bin/env python3
"""Export a PROMETHEUS checkpoint (or a seeded preset) to GGUF.

Also writes a JSON file with reference logits so the C++ runtime can be checked
bit-for-bit-ish against PyTorch (``runtime_cpp`` ``forward`` command)::

    python scripts/export_gguf.py --preset tiny --type q8_0 \
        --out build/tiny_q8_0.gguf --reference build/tiny_q8_0.ref.json --tokens 1,2,3,4,5

For quantised exports the reference logits are computed with the *dequantised*
weights loaded back from the GGUF file, so the comparison isolates the runtime
(kernels, attention, routing) from the quantisation error itself.

Presets:
  tiny   ~1M params, every dim a multiple of 32 (fast cross-language checks)
  debug  ~140M params (configs/prometheus_debug_150m.yaml)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prometheus.model.config import PrometheusConfig, RopeConfig, load_config  # noqa: E402
from prometheus.model.transformer import PrometheusForCausalLM  # noqa: E402
from prometheus.quantization.quantize_gguf import (  # noqa: E402
    GGMLType,
    GGUFReader,
    export_model_to_gguf,
    gguf_tensor_name,
)

TYPES = {"f32": GGMLType.F32, "f16": GGMLType.F16, "q8_0": GGMLType.Q8_0, "q4_0": GGMLType.Q4_0}


def tiny_config(yarn: bool = True) -> PrometheusConfig:
    return PrometheusConfig(
        vocab_size=256,
        hidden_size=64,
        num_hidden_layers=3,
        num_dense_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_routed_experts=8,
        num_shared_experts=2,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        dense_intermediate_size=128,
        max_position_embeddings=1024,
        rope=(
            RopeConfig(theta=10_000.0, scaling="yarn", factor=4.0, original_max_position_embeddings=256)
            if yarn
            else RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=1024)
        ),
    )


def build_model(preset: str, seed: int) -> PrometheusForCausalLM:
    torch.manual_seed(seed)
    if preset == "tiny":
        cfg = tiny_config()
    elif preset == "debug":
        cfg = load_config(ROOT / "configs" / "prometheus_debug_150m.yaml")
    else:
        cfg = load_config(preset)
    model = PrometheusForCausalLM(cfg).eval()
    # Give the balancing bias non-trivial values so the runtime's bias-shifted
    # top-k selection is actually exercised by the cross-check.
    with torch.no_grad():
        for block in model.moe_layers():
            block.gate.balance_bias.copy_(torch.linspace(-0.05, 0.05, block.gate.num_experts))
    return model


def load_dequantized(model: PrometheusForCausalLM, path: Path) -> None:
    """Overwrite model weights with the values stored in the GGUF file."""
    reader = GGUFReader(path)
    state = model.state_dict()
    with torch.no_grad():
        for name, tensor in state.items():
            if name.endswith(("load_ema", "update_count", "accum_counts")):
                continue
            if name.endswith("mlp.experts.gate_up_proj"):
                prefix = name.rsplit(".mlp.", 1)[0].replace("model.layers.", "blk.")
                g = reader.tensor(f"{prefix}.ffn_gate_exps.weight")
                u = reader.tensor(f"{prefix}.ffn_up_exps.weight")
                tensor.copy_(torch.from_numpy(np.concatenate([g, u], axis=0)))
                continue
            tensor.copy_(torch.from_numpy(reader.tensor(gguf_tensor_name(name)).copy()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="tiny", help="tiny | debug | path/to/config.yaml")
    ap.add_argument("--checkpoint", default=None, help="optional state_dict .pt to load")
    ap.add_argument("--type", default="f32", choices=sorted(TYPES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default=None, help="write reference logits JSON here")
    ap.add_argument("--tokens", default="1,2,3,4,5")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model = build_model(args.preset, args.seed)
    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"), strict=False)
    info = export_model_to_gguf(model, out, weight_type=TYPES[args.type])
    print(f"wrote {out} ({info['bytes']:,} bytes, {info['tensors']} tensors, {info['parameters']:,} params)")

    if args.reference:
        tokens = [int(t) for t in args.tokens.split(",") if t.strip()]
        load_dequantized(model, out)
        ids = torch.tensor([tokens])
        with torch.no_grad():
            logits = model(ids).logits[0]
        ref = {
            "gguf": str(out),
            "type": args.type,
            "tokens": tokens,
            "logits_last": logits[-1].tolist(),
            "argmax": logits.argmax(-1).tolist(),
            "vocab_size": model.cfg.vocab_size,
        }
        Path(args.reference).write_text(json.dumps(ref), encoding="utf-8")
        print(f"wrote reference logits for {len(tokens)} tokens -> {args.reference}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
