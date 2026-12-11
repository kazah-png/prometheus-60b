"""GGUF v3 writer/reader and bit-exact Q8_0 / Q4_0 block quantisation.

The byte layout follows ggml exactly, so files written here open in the C++
runtime (``runtime_cpp/src/gguf_loader.cpp``) and in llama.cpp-family tools:

* header: ``b"GGUF"``, ``uint32 version=3``, ``uint64 n_tensors``, ``uint64 n_kv``
* KV pairs: ``gguf_string key``, ``uint32 type``, value
* tensor infos: ``name``, ``uint32 n_dims``, ``uint64 ne[n_dims]`` (**fastest dim
  first**, i.e. reversed numpy shape), ``uint32 ggml_type``, ``uint64 offset``
* padding to ``general.alignment`` (32), then tensor data, each tensor aligned.

Block formats (32 weights per block):

* ``Q8_0``: ``fp16 d`` + ``int8 qs[32]`` = 34 bytes, ``x = d * q``,
  ``d = max|x| / 127``.
* ``Q4_0``: ``fp16 d`` + ``uint8 qs[16]`` = 18 bytes; ``d = max_signed / -8``,
  ``q = clamp(round(x/d + 8.5), 0, 15)``, low nibble holds weight ``j`` and the
  high nibble weight ``j + 16``, ``x = d * (q - 8)``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, List, Mapping, Optional, Tuple, Union

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
DEFAULT_ALIGNMENT = 32
QK = 32  # weights per quantisation block


class GGMLType(IntEnum):
    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q8_0 = 8


class GGUFValueType(IntEnum):
    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12


BLOCK_BYTES = {GGMLType.Q8_0: 34, GGMLType.Q4_0: 18}
SCALAR_FMT = {
    GGUFValueType.UINT8: "<B",
    GGUFValueType.INT8: "<b",
    GGUFValueType.UINT16: "<H",
    GGUFValueType.INT16: "<h",
    GGUFValueType.UINT32: "<I",
    GGUFValueType.INT32: "<i",
    GGUFValueType.FLOAT32: "<f",
    GGUFValueType.BOOL: "<?",
    GGUFValueType.UINT64: "<Q",
    GGUFValueType.INT64: "<q",
    GGUFValueType.FLOAT64: "<d",
}


# --------------------------------------------------------------------------- #
# Block quantisation (vectorised numpy, bit-exact with ggml reference code)
# --------------------------------------------------------------------------- #
def _blocks(x: np.ndarray) -> np.ndarray:
    flat = np.ascontiguousarray(x, dtype=np.float32).reshape(-1)
    if flat.size % QK:
        raise ValueError(f"tensor size {flat.size} is not a multiple of {QK}")
    return flat.reshape(-1, QK)


def quantize_q8_0(x: np.ndarray) -> bytes:
    b = _blocks(x)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0)
    q = np.round(b * inv[:, None]).clip(-128, 127).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def dequantize_q8_0(data: bytes, n: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8, count=(n // QK) * 34).reshape(-1, 34)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    q = raw[:, 2:].copy().view(np.int8).astype(np.float32)
    return (q * d[:, None]).reshape(-1)


def quantize_q4_0(x: np.ndarray) -> bytes:
    b = _blocks(x)
    idx = np.abs(b).argmax(axis=1)
    max_signed = b[np.arange(b.shape[0]), idx]
    d = max_signed / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0)
    q = np.minimum(15, (b * inv[:, None] + 8.5).astype(np.int8).astype(np.int32)).clip(0, 15).astype(np.uint8)
    lo, hi = q[:, :16], q[:, 16:]
    qs = (lo | (hi << 4)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = qs
    return out.tobytes()


def dequantize_q4_0(data: bytes, n: int) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8, count=(n // QK) * 18).reshape(-1, 18)
    d = raw[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
    qs = raw[:, 2:]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    vals = np.concatenate([lo, hi], axis=1)
    return (vals * d[:, None]).reshape(-1)


def tensor_nbytes(ggml_type: GGMLType, n: int) -> int:
    if ggml_type == GGMLType.F32:
        return 4 * n
    if ggml_type == GGMLType.F16:
        return 2 * n
    return (n // QK) * BLOCK_BYTES[ggml_type]


def encode_tensor(x: np.ndarray, ggml_type: GGMLType) -> bytes:
    if ggml_type == GGMLType.F32:
        return np.ascontiguousarray(x, dtype=np.float32).tobytes()
    if ggml_type == GGMLType.F16:
        return np.ascontiguousarray(x, dtype=np.float16).tobytes()
    if ggml_type == GGMLType.Q8_0:
        return quantize_q8_0(x)
    if ggml_type == GGMLType.Q4_0:
        return quantize_q4_0(x)
    raise ValueError(f"unsupported ggml type {ggml_type}")


def decode_tensor(data: bytes, ggml_type: GGMLType, shape: Tuple[int, ...]) -> np.ndarray:
    n = int(np.prod(shape)) if shape else 1
    if ggml_type == GGMLType.F32:
        arr = np.frombuffer(data, dtype=np.float32, count=n)
    elif ggml_type == GGMLType.F16:
        arr = np.frombuffer(data, dtype=np.float16, count=n).astype(np.float32)
    elif ggml_type == GGMLType.Q8_0:
        arr = dequantize_q8_0(data, n)
    elif ggml_type == GGMLType.Q4_0:
        arr = dequantize_q4_0(data, n)
    else:
        raise ValueError(f"unsupported ggml type {ggml_type}")
    return arr.reshape(shape)


def quantization_error(x: np.ndarray, ggml_type: GGMLType) -> Dict[str, float]:
    """RMSE, max-abs error and signal-to-quantisation-noise ratio (dB)."""
    y = decode_tensor(encode_tensor(x, ggml_type), ggml_type, x.shape)
    err = (x.astype(np.float32) - y).reshape(-1)
    signal = float(np.mean(x.astype(np.float64) ** 2))
    noise = float(np.mean(err.astype(np.float64) ** 2))
    return {
        "rmse": float(np.sqrt(noise)),
        "max_abs": float(np.abs(err).max()),
        "sqnr_db": float(10 * np.log10(signal / noise)) if noise > 0 else float("inf"),
        "bits_per_weight": 8.0 * tensor_nbytes(ggml_type, x.size) / x.size,
    }


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #
def _pack_string(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _infer_type(value: Any) -> GGUFValueType:
    if isinstance(value, bool):
        return GGUFValueType.BOOL
    if isinstance(value, int):
        return GGUFValueType.INT64 if value < 0 or value > 0xFFFFFFFF else GGUFValueType.UINT32
    if isinstance(value, float):
        return GGUFValueType.FLOAT32
    if isinstance(value, str):
        return GGUFValueType.STRING
    if isinstance(value, (list, tuple)):
        return GGUFValueType.ARRAY
    raise TypeError(f"cannot encode {type(value)} in GGUF")


def _pack_value(value: Any, vtype: GGUFValueType) -> bytes:
    if vtype == GGUFValueType.STRING:
        return _pack_string(value)
    if vtype == GGUFValueType.ARRAY:
        if not value:
            return struct.pack("<IQ", GGUFValueType.UINT32, 0)
        etype = _infer_type(value[0])
        if etype == GGUFValueType.INT64 or any(isinstance(v, int) and not isinstance(v, bool) and v > 0xFFFFFFFF for v in value):
            etype = GGUFValueType.INT64 if isinstance(value[0], int) else etype
        body = b"".join(_pack_value(v, etype) for v in value)
        return struct.pack("<IQ", etype, len(value)) + body
    return struct.pack(SCALAR_FMT[vtype], value)


@dataclass
class _PendingTensor:
    name: str
    shape: Tuple[int, ...]
    ggml_type: GGMLType
    data: bytes


@dataclass
class GGUFWriter:
    """Accumulate metadata + tensors, then ``write(path)`` in one pass."""

    alignment: int = DEFAULT_ALIGNMENT
    metadata: Dict[str, Tuple[GGUFValueType, Any]] = field(default_factory=dict)
    tensors: List[_PendingTensor] = field(default_factory=list)

    def add(self, key: str, value: Any, vtype: Optional[GGUFValueType] = None) -> None:
        self.metadata[key] = (vtype or _infer_type(value), value)

    def add_tensor(self, name: str, array: np.ndarray, ggml_type: GGMLType = GGMLType.F32) -> None:
        if any(t.name == name for t in self.tensors):
            raise ValueError(f"duplicate tensor {name}")
        arr = np.ascontiguousarray(array, dtype=np.float32)
        if ggml_type in BLOCK_BYTES and arr.shape[-1] % QK:
            raise ValueError(f"{name}: last dim {arr.shape[-1]} not divisible by {QK} for {ggml_type.name}")
        self.tensors.append(_PendingTensor(name, tuple(arr.shape), ggml_type, encode_tensor(arr, ggml_type)))

    def _pad(self, n: int) -> int:
        return (self.alignment - n % self.alignment) % self.alignment

    def write(self, path: Union[str, Path]) -> Dict[str, int]:
        self.metadata.setdefault("general.alignment", (GGUFValueType.UINT32, self.alignment))
        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.metadata))
        for key, (vtype, value) in self.metadata.items():
            header += _pack_string(key) + struct.pack("<I", vtype) + _pack_value(value, vtype)
        offset = 0
        offsets = []
        for t in self.tensors:
            offsets.append(offset)
            offset += len(t.data) + self._pad(len(t.data))
        for t, off in zip(self.tensors, offsets):
            dims = list(reversed(t.shape))  # ggml: ne[0] is the fastest dimension
            header += _pack_string(t.name) + struct.pack("<I", len(dims))
            header += struct.pack(f"<{len(dims)}Q", *dims)
            header += struct.pack("<IQ", t.ggml_type, off)
        header += b"\x00" * self._pad(len(header))
        data_start = len(header)
        with open(path, "wb") as fh:
            fh.write(header)
            for t in self.tensors:
                fh.write(t.data)
                fh.write(b"\x00" * self._pad(len(t.data)))
        return {"data_offset": data_start, "bytes": data_start + offset, "tensors": len(self.tensors)}


# --------------------------------------------------------------------------- #
# Reader (used by tests and by export verification)
# --------------------------------------------------------------------------- #
@dataclass
class GGUFTensorInfo:
    name: str
    shape: Tuple[int, ...]  # numpy order
    ggml_type: GGMLType
    offset: int

    @property
    def n_elements(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    @property
    def nbytes(self) -> int:
        return tensor_nbytes(self.ggml_type, self.n_elements)


class GGUFReader:
    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self._buf = np.memmap(self.path, dtype=np.uint8, mode="r")
        self._pos = 0
        if bytes(self._buf[:4]) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        self._pos = 4
        self.version = self._read("<I")
        if self.version != GGUF_VERSION:
            raise ValueError(f"unsupported GGUF version {self.version}")
        n_tensors = self._read("<Q")
        n_kv = self._read("<Q")
        self.metadata: Dict[str, Any] = {}
        for _ in range(n_kv):
            key = self._read_string()
            vtype = GGUFValueType(self._read("<I"))
            self.metadata[key] = self._read_value(vtype)
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        for _ in range(n_tensors):
            name = self._read_string()
            n_dims = self._read("<I")
            dims = [self._read("<Q") for _ in range(n_dims)]
            ttype = GGMLType(self._read("<I"))
            off = self._read("<Q")
            self.tensors[name] = GGUFTensorInfo(name, tuple(reversed(dims)), ttype, off)
        align = int(self.metadata.get("general.alignment", DEFAULT_ALIGNMENT))
        self.data_offset = self._pos + (align - self._pos % align) % align

    def _read(self, fmt: str):
        size = struct.calcsize(fmt)
        (val,) = struct.unpack(fmt, bytes(self._buf[self._pos : self._pos + size]))
        self._pos += size
        return val

    def _read_string(self) -> str:
        n = self._read("<Q")
        s = bytes(self._buf[self._pos : self._pos + n]).decode("utf-8")
        self._pos += n
        return s

    def _read_value(self, vtype: GGUFValueType):
        if vtype == GGUFValueType.STRING:
            return self._read_string()
        if vtype == GGUFValueType.ARRAY:
            etype = GGUFValueType(self._read("<I"))
            n = self._read("<Q")
            return [self._read_value(etype) for _ in range(n)]
        return self._read(SCALAR_FMT[vtype])

    def raw(self, name: str) -> bytes:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        return bytes(self._buf[start : start + info.nbytes])

    def tensor(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        return decode_tensor(self.raw(name), info.ggml_type, info.shape)


# --------------------------------------------------------------------------- #
# Model export
# --------------------------------------------------------------------------- #
def gguf_tensor_name(torch_name: str) -> str:
    """Map PyTorch parameter names onto llama.cpp-style GGUF names."""
    table = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if torch_name in table:
        return table[torch_name]
    parts = torch_name.split(".")
    if parts[:2] == ["model", "layers"]:
        i = parts[2]
        rest = ".".join(parts[3:])
        sub = {
            "input_layernorm.weight": "attn_norm.weight",
            "post_attention_layernorm.weight": "ffn_norm.weight",
            "self_attn.q_proj.weight": "attn_q.weight",
            "self_attn.k_proj.weight": "attn_k.weight",
            "self_attn.v_proj.weight": "attn_v.weight",
            "self_attn.o_proj.weight": "attn_output.weight",
            "mlp.gate_proj.weight": "ffn_gate.weight",
            "mlp.up_proj.weight": "ffn_up.weight",
            "mlp.down_proj.weight": "ffn_down.weight",
            "mlp.gate.weight": "ffn_gate_inp.weight",
            "mlp.gate.balance_bias": "exp_probs_b.bias",
            "mlp.experts.down_proj": "ffn_down_exps.weight",
            "mlp.shared_experts.gate_proj.weight": "ffn_gate_shexp.weight",
            "mlp.shared_experts.up_proj.weight": "ffn_up_shexp.weight",
            "mlp.shared_experts.down_proj.weight": "ffn_down_shexp.weight",
        }
        if rest in sub:
            return f"blk.{i}.{sub[rest]}"
    raise KeyError(f"no GGUF mapping for {torch_name}")


def choose_type(name: str, shape: Tuple[int, ...], weight_type: GGMLType) -> GGMLType:
    """Norms, biases, router and anything not block-aligned stay F32."""
    if len(shape) < 2 or shape[-1] % QK:
        return GGMLType.F32
    if "norm" in name or "ffn_gate_inp" in name or name.endswith(".bias"):
        return GGMLType.F32
    return weight_type


def export_model_to_gguf(model, path: Union[str, Path], weight_type: GGMLType = GGMLType.F32) -> Dict[str, Any]:
    """Serialise a :class:`PrometheusForCausalLM` to GGUF (``general.architecture=prometheus``)."""
    import torch

    from ..model.config import AGENTIC_SPECIAL_TOKENS

    cfg = model.cfg
    w = GGUFWriter()
    arch = "prometheus"
    w.add("general.architecture", arch)
    w.add("general.name", "PROMETHEUS-60B-family")
    w.add("general.file_type", int(weight_type), GGUFValueType.UINT32)
    meta = {
        "context_length": cfg.max_position_embeddings,
        "embedding_length": cfg.hidden_size,
        "block_count": cfg.num_hidden_layers,
        "leading_dense_block_count": cfg.num_dense_layers,
        "feed_forward_length": cfg.dense_intermediate_size,
        "expert_feed_forward_length": cfg.moe_intermediate_size,
        "expert_count": cfg.num_routed_experts,
        "expert_used_count": cfg.num_experts_per_tok,
        "expert_shared_count": cfg.num_shared_experts,
        "attention.head_count": cfg.num_attention_heads,
        "attention.head_count_kv": cfg.num_key_value_heads,
        "attention.key_length": cfg.head_dim,
        "vocab_size": cfg.vocab_size,
    }
    for k, v in meta.items():
        w.add(f"{arch}.{k}", int(v), GGUFValueType.UINT32)
    w.add(f"{arch}.attention.layer_norm_rms_epsilon", float(cfg.rms_norm_eps))
    w.add(f"{arch}.expert_weights_scale", float(cfg.route_scale))
    w.add(f"{arch}.expert_gating_func", 2 if cfg.gate_fn == "sigmoid" else 1, GGUFValueType.UINT32)
    w.add(f"{arch}.rope.freq_base", float(cfg.rope.theta))
    w.add(f"{arch}.rope.scaling.type", cfg.rope.scaling)
    w.add(f"{arch}.rope.scaling.factor", float(cfg.rope.factor))
    w.add(f"{arch}.rope.scaling.original_context_length", int(cfg.rope.original_max_position_embeddings), GGUFValueType.UINT32)
    w.add(f"{arch}.rope.scaling.attn_factor", float(cfg.rope.resolved_attention_factor() if cfg.rope.scaling == "yarn" else 1.0))
    w.add("tokenizer.ggml.special_tokens", list(AGENTIC_SPECIAL_TOKENS))

    # The exact (YaRN-adjusted) inverse frequencies, so the runtime never has
    # to re-derive the ramp and cannot drift from the training code.
    w.add_tensor("rope_freqs.weight", model.model.rotary.inv_freq.detach().cpu().numpy(), GGMLType.F32)

    n_params = 0
    state = model.state_dict()
    for name, tensor in state.items():
        if name.endswith("load_ema") or name.endswith("update_count") or name.endswith("accum_counts"):
            continue
        arr = tensor.detach().float().cpu().numpy()
        if name.endswith("mlp.experts.gate_up_proj"):
            e = arr.shape[0] // 2
            prefix = name.rsplit(".mlp.", 1)[0].replace("model.layers.", "blk.")
            for sub, part in (("ffn_gate_exps.weight", arr[:e]), ("ffn_up_exps.weight", arr[e:])):
                gname = f"{prefix}.{sub}"
                w.add_tensor(gname, part, choose_type(gname, part.shape, weight_type))
            n_params += arr.size
            continue
        gname = gguf_tensor_name(name)
        w.add_tensor(gname, arr, choose_type(gname, arr.shape, weight_type))
        n_params += arr.size
    info = w.write(path)
    info["parameters"] = n_params
    return info


__all__ = [
    "GGMLType",
    "GGUFValueType",
    "GGUFWriter",
    "GGUFReader",
    "GGUFTensorInfo",
    "quantize_q8_0",
    "dequantize_q8_0",
    "quantize_q4_0",
    "dequantize_q4_0",
    "encode_tensor",
    "decode_tensor",
    "quantization_error",
    "tensor_nbytes",
    "export_model_to_gguf",
    "gguf_tensor_name",
    "choose_type",
]
