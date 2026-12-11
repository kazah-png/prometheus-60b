"""GGUF layout, block quantisation accuracy, AWQ invariants, export roundtrip."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from prometheus.quantization.awq_calibration import (  # noqa: E402
    apply_scales,
    calibrate_model,
    fake_quant_q4_0,
    fake_quant_q8_0,
    search_scales,
)
from prometheus.quantization.quantize_gguf import (  # noqa: E402
    GGMLType,
    GGUFReader,
    GGUFWriter,
    dequantize_q4_0,
    dequantize_q8_0,
    export_model_to_gguf,
    quantization_error,
    quantize_q4_0,
    quantize_q8_0,
    tensor_nbytes,
)


def test_q8_0_block_layout_and_roundtrip():
    x = np.linspace(-1, 1, 64, dtype=np.float32)
    raw = quantize_q8_0(x)
    assert len(raw) == 2 * 34
    d = np.frombuffer(raw[:2], dtype=np.float16)[0]
    assert float(d) == pytest.approx(float(np.abs(x[:32]).max()) / 127, rel=1e-3)
    y = dequantize_q8_0(raw, 64)
    assert np.abs(x - y).max() < 1.0 / 127 + 1e-3


def test_q4_0_matches_ggml_reference_semantics():
    # one block, max-magnitude element is negative -> d positive
    x = np.zeros(32, dtype=np.float32)
    x[0] = -8.0
    x[16] = 4.0
    raw = quantize_q4_0(x)
    assert len(raw) == 18
    d = float(np.frombuffer(raw[:2], dtype=np.float16)[0])
    assert d == pytest.approx(1.0)
    qs = np.frombuffer(raw[2:], dtype=np.uint8)
    # weight 0 -> q = 0 (low nibble of byte 0); weight 16 -> q = 12 (high nibble of byte 0)
    assert qs[0] & 0x0F == 0
    assert qs[0] >> 4 == 12
    y = dequantize_q4_0(raw, 32)
    assert y[0] == pytest.approx(-8.0)
    assert y[16] == pytest.approx(4.0)


@pytest.mark.parametrize("ttype,min_sqnr", [(GGMLType.Q8_0, 38.0), (GGMLType.Q4_0, 17.0), (GGMLType.F16, 60.0)])
def test_quantization_sqnr_on_gaussian_weights(ttype, min_sqnr):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 256)).astype(np.float32) * 0.02
    stats = quantization_error(w, ttype)
    assert stats["sqnr_db"] > min_sqnr, stats


def test_bits_per_weight():
    assert tensor_nbytes(GGMLType.Q8_0, 32) * 8 / 32 == 8.5
    assert tensor_nbytes(GGMLType.Q4_0, 32) * 8 / 32 == 4.5


def test_torch_fake_quant_matches_numpy_bit_for_bit():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((8, 64)).astype(np.float32)
    np_q4 = dequantize_q4_0(quantize_q4_0(w), w.size).reshape(w.shape)
    np_q8 = dequantize_q8_0(quantize_q8_0(w), w.size).reshape(w.shape)
    assert np.allclose(fake_quant_q4_0(torch.from_numpy(w)).numpy(), np_q4, atol=1e-6)
    assert np.allclose(fake_quant_q8_0(torch.from_numpy(w)).numpy(), np_q8, atol=1e-6)


def test_gguf_header_bytes(tmp_path):
    w = GGUFWriter()
    w.add("general.architecture", "prometheus")
    w.add_tensor("a", np.ones((2, 32), dtype=np.float32), GGMLType.Q8_0)
    path = tmp_path / "x.gguf"
    info = w.write(path)
    raw = path.read_bytes()
    assert raw[:4] == b"GGUF"
    version, n_tensors, n_kv = struct.unpack("<IQQ", raw[4:24])
    assert (version, n_tensors, n_kv) == (3, 1, 2)  # architecture + alignment
    assert info["data_offset"] % 32 == 0


def test_gguf_roundtrip_metadata_and_tensors(tmp_path):
    rng = np.random.default_rng(2)
    w = GGUFWriter()
    w.add("general.architecture", "prometheus")
    w.add("prometheus.block_count", 3)
    w.add("prometheus.rope.freq_base", 1e6)
    w.add("tokenizer.ggml.special_tokens", ["<|im_start|>", "<|im_end|>"])
    w.add("flag", True)
    a = rng.standard_normal((4, 64)).astype(np.float32)
    b = rng.standard_normal((3, 5)).astype(np.float32)  # not block aligned -> F32
    w.add_tensor("a", a, GGMLType.Q4_0)
    w.add_tensor("b", b, GGMLType.F32)
    w.add_tensor("c", a, GGMLType.F16)
    path = tmp_path / "rt.gguf"
    w.write(path)
    r = GGUFReader(path)
    assert r.metadata["prometheus.block_count"] == 3
    assert r.metadata["prometheus.rope.freq_base"] == pytest.approx(1e6)
    assert r.metadata["tokenizer.ggml.special_tokens"] == ["<|im_start|>", "<|im_end|>"]
    assert r.metadata["flag"] is True
    assert r.tensors["a"].shape == (4, 64)
    assert r.tensors["a"].ggml_type == GGMLType.Q4_0
    assert np.array_equal(r.tensor("b"), b)
    assert np.allclose(r.tensor("c"), a, atol=1e-3)
    assert np.abs(r.tensor("a") - a).max() < 0.6
    for info in r.tensors.values():
        assert (r.data_offset + info.offset) % 32 == 0


def test_writer_rejects_misaligned_quant(tmp_path):
    w = GGUFWriter()
    with pytest.raises(ValueError, match="not divisible"):
        w.add_tensor("bad", np.ones((2, 10), dtype=np.float32), GGMLType.Q8_0)


def test_awq_never_worse_than_rtn_and_helps_with_outlier_channels():
    torch.manual_seed(0)
    w = torch.randn(64, 128) * 0.02
    x = torch.randn(256, 128)
    x[:, :4] *= 25.0  # a few salient input channels, as AWQ observes in LLMs
    res = search_scales(w, x, quant="q4_0")
    assert res.awq_error <= res.rtn_error + 1e-12
    assert res.improvement > 0.05, res.grid
    assert res.alpha > 0


def test_apply_scales_is_mathematically_equivalent_without_quant():
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 16, bias=False)
    x = torch.randn(5, 64)
    ref = lin(x)
    s = torch.rand(64) + 0.5
    inv = apply_scales(lin, s, quant=None)
    assert torch.allclose(lin(x * inv), ref, atol=1e-5)


def test_calibrate_model_end_to_end(tiny_moe_cfg):
    from prometheus.model.transformer import PrometheusForCausalLM

    torch.manual_seed(0)
    model = PrometheusForCausalLM(tiny_moe_cfg)
    batches = [torch.randint(0, tiny_moe_cfg.vocab_size, (1, 16)) for _ in range(2)]
    results = calibrate_model(model, batches, include=lambda n: "self_attn" in n)
    assert results
    assert all(r.awq_error <= r.rtn_error + 1e-12 for r in results.values())


@pytest.mark.parametrize("ttype", ["f32", "q8_0", "q4_0"])
def test_export_script_reference_logits(tmp_path, ttype):
    import json

    import export_gguf

    out = tmp_path / f"tiny_{ttype}.gguf"
    ref = tmp_path / f"tiny_{ttype}.json"
    assert export_gguf.main(["--preset", "tiny", "--type", ttype, "--out", str(out), "--reference", str(ref)]) == 0
    r = GGUFReader(out)
    assert r.metadata["general.architecture"] == "prometheus"
    assert r.metadata["prometheus.expert_count"] == 8
    assert "rope_freqs.weight" in r.tensors
    assert "blk.1.ffn_gate_exps.weight" in r.tensors
    assert r.tensors["blk.1.ffn_gate_exps.weight"].shape == (8, 32, 64)
    payload = json.loads(ref.read_text())
    assert len(payload["logits_last"]) == 256
    if ttype != "f32":
        assert r.tensors["blk.0.attn_q.weight"].ggml_type.name == ttype.upper()
        # router and norms stay F32 regardless of the weight type
        assert r.tensors["blk.1.ffn_gate_inp.weight"].ggml_type == GGMLType.F32


def test_export_parameter_count_matches_model(tmp_path):
    import export_gguf

    model = export_gguf.build_model("tiny", seed=0)
    info = export_model_to_gguf(model, tmp_path / "m.gguf")
    assert info["parameters"] == model.cfg.total_parameters()
