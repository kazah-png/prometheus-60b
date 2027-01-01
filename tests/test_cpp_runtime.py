"""Cross-language check: C++ runtime logits vs PyTorch on the same GGUF file.

Skipped automatically when ``prometheus-run`` has not been built
(``cmake -S . -B build && cmake --build build``) or ``PROMETHEUS_RUN`` is unset.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def find_binary() -> Path | None:
    env = os.environ.get("PROMETHEUS_RUN")
    if env and Path(env).exists():
        return Path(env)
    for cand in ("build/prometheus-run.exe", "build/prometheus-run", "build/Release/prometheus-run.exe"):
        p = ROOT / cand
        if p.exists():
            return p
    found = shutil.which("prometheus-run")
    return Path(found) if found else None


BIN = find_binary()
pytestmark = pytest.mark.skipif(BIN is None, reason="prometheus-run not built")

TOKENS = "3,1,4,1,5,9,2,6"


def run(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(BIN), *args], capture_output=True, text=True, timeout=120, check=False)


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    import export_gguf

    out = {}
    d = tmp_path_factory.mktemp("gguf")
    for t in ("f32", "q8_0", "q4_0"):
        g, r = d / f"tiny_{t}.gguf", d / f"tiny_{t}.json"
        assert export_gguf.main(["--preset", "tiny", "--type", t, "--out", str(g), "--reference", str(r), "--tokens", TOKENS]) == 0
        out[t] = (g, json.loads(r.read_text()))
    return out


@pytest.mark.parametrize("ttype", ["f32", "q8_0", "q4_0"])
def test_exact_mode_matches_pytorch(exported, ttype):
    gguf, ref = exported[ttype]
    proc = run("forward", str(gguf), "--tokens", TOKENS, "--kv", "f32", "--exact", "--json")
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    diff = max(abs(a - b) for a, b in zip(got["logits_last"], ref["logits_last"]))
    assert diff < 1e-4, diff
    assert got["argmax"] == ref["argmax"]
    assert got["position"] == len(ref["tokens"])


@pytest.mark.parametrize("ttype", ["f32", "q8_0", "q4_0"])
def test_fast_mode_tracks_pytorch(exported, ttype):
    gguf, ref = exported[ttype]
    proc = run("forward", str(gguf), "--tokens", TOKENS, "--json")  # Q8_0 KV + Q8_0 activations
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    scale = max(abs(x) for x in ref["logits_last"])
    diff = max(abs(a - b) for a, b in zip(got["logits_last"], ref["logits_last"]))
    # Not a tight bound on purpose.  Q8_0 activations perturb the hidden state by
    # ~1e-3, and in this random tiny model the router's 2nd/3rd-choice margin can
    # be as small as ~2e-4 (measured), so a top-k flip -- an inherent MoE
    # discontinuity, not a kernel error -- can move logits by ~8% of their range.
    # Kernel exactness is covered by test_exact_mode_matches_pytorch (<1e-4).
    assert diff < 0.15 * scale + 1e-3, (diff, scale)
    agree = sum(a == b for a, b in zip(got["argmax"], ref["argmax"])) / len(ref["argmax"])
    assert agree >= 0.75, (got["argmax"], ref["argmax"])
    # Q8_0 KV: 3 layers * 2 * (1 kv head * 32) values -> 3 * 2 * 34 bytes
    assert got["kv_bytes_per_token"] == 3 * 2 * 34


def test_expert_cache_does_not_change_logits(exported):
    gguf, _ = exported["q4_0"]
    base = json.loads(run("forward", str(gguf), "--tokens", TOKENS, "--json").stdout)
    cached = run("forward", str(gguf), "--tokens", TOKENS, "--json", "--expert-cache-mb", "0.01")
    assert cached.returncode == 0, cached.stderr
    cached = json.loads(cached.stdout)
    assert cached["logits_last"] == base["logits_last"]
    off = cached["offload"]
    assert off["hits"] + off["misses"] == len(TOKENS.split(",")) * 2 * 2  # tokens * moe layers * top-k


def test_inspect_reports_header_and_residency(exported):
    gguf, _ = exported["q8_0"]
    proc = run("inspect", str(gguf), "--vram-mb", "1", "--ctx", "256")
    assert proc.returncode == 0, proc.stderr
    assert "version   : 3" in proc.stdout
    assert "general.architecture" in proc.stdout
    assert "expert LRU cache" in proc.stdout


def test_cuda_experts_match_cpu_when_gpu_present(exported):
    """Experts resident in VRAM (NVRTC kernels) must reproduce the CPU logits."""
    info = run("info").stdout
    if "cuda: unavailable" in info or "cuda:" not in info:
        pytest.skip("no usable CUDA driver/NVRTC on this host")
    gguf, ref = exported["q4_0"]
    args = ("forward", str(gguf), "--tokens", TOKENS, "--kv", "f32", "--exact", "--json")
    proc = run(*args, "--cuda-experts", "--expert-cache-mb", "0.02")
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    diff = max(abs(a - b) for a, b in zip(got["logits_last"], ref["logits_last"]))
    assert diff < 1e-4, diff
    assert got["offload"]["misses"] > 0


def test_selftest_passes():
    proc = run("selftest")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "SELFTEST PASSED" in proc.stdout


def test_bad_file_is_rejected(tmp_path):
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"NOPE" + b"\x00" * 64)
    proc = run("inspect", str(bad))
    assert proc.returncode != 0
    assert "not a GGUF file" in proc.stderr


def test_inspect_escapes_inert_metadata_and_tensor_labels(tmp_path):
    # Independent byte-level v3 header with no model or inference.
    def string(value: bytes) -> bytes:
        return struct.pack("<Q", len(value)) + value

    raw = bytes(range(256))
    name = b"fixture.\n\x1b[0m\xc3\xa9"
    header = (
        b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
        + string(b"fixture.bytes") + struct.pack("<I", 8) + string(raw)
        + string(name) + struct.pack("<IQIQ", 1, 1, 0, 0)
    )
    path = tmp_path / "inspect.gguf"
    path.write_bytes(header + bytes((-len(header)) % 32) + bytes(4))
    proc = subprocess.run([str(BIN), "inspect", str(path)], capture_output=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    # Compare every serialized byte through a separate Python reference.
    escaped = b'"' + b"".join(
        b"\\" + bytes([value]) if value in (34, 92)
        else bytes([value]) if 32 <= value < 127
        else f"\\x{value:02X}".encode("ascii")
        for value in raw
    ) + b'"'
    assert escaped in proc.stdout
    assert b'"fixture.\\x0A\\x1B[0m\\xC3\\xA9"' in proc.stdout
    assert all(value == 10 or value == 13 or 32 <= value < 127 for value in proc.stdout)


def test_inspect_preserves_numeric_diagnostics_and_long_keys(tmp_path):
    def string(value: bytes) -> bytes:
        return struct.pack("<Q", len(value)) + value

    key = b"fixture." + b"long" * 24
    records = [
        (key, 12, struct.pack("<Q", 0x3FF0000000000001)),
        (b"fixture.negativezero", 12, struct.pack("<Q", 0x8000000000000000)),
        (b"fixture.subnormal", 12, struct.pack("<Q", 1)),
        (b"fixture.float32", 6, struct.pack("<I", 0x3F800001)),
        (b"fixture.uintmax", 10, struct.pack("<Q", (1 << 64)-1)),
        (b"fixture.array", 9, struct.pack("<IQ3Q", 12, 3,
                                           0x7FF0000000000000,
                                           0xFFF0000000000000,
                                           0x7FF8000000000000)),
    ]
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, len(records))
    header += b"".join(string(name) + struct.pack("<I", kind) + payload
                       for name, kind, payload in records)
    path = tmp_path / "numbers.gguf"
    path.write_bytes(header + bytes((-len(header)) % 32))
    proc = subprocess.run([str(BIN), "inspect", str(path)], capture_output=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    def field(name):
        line, = [line for line in lines if line.startswith(b"  " + name + b" ")]
        return line[len(name)+2:].strip()
    assert field(key) == b"1.0000000000000002"
    assert struct.pack("<d", float(field(b"fixture.subnormal"))) == struct.pack("<Q", 1)
    assert field(b"fixture.negativezero") == b"-0"
    assert struct.pack("<f", float(field(b"fixture.float32"))) == struct.pack("<I", 0x3F800001)
    assert field(b"fixture.uintmax") == b"18446744073709551615"
    assert field(b"fixture.array") == b"[inf, -inf, nan]"


def test_inspect_bounds_each_nested_array(tmp_path):
    # Independent inert header; report the first eight children at both
    # levels without reading or executing a model.
    key = b"fixture.nested"
    arrays = [list(range(i * 100, i * 100 + (0 if i == 0 else i + 8)))
              for i in range(10)]
    header = (b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
              + struct.pack("<Q", len(key)) + key
              + struct.pack("<IIQ", 9, 9, len(arrays)))
    for row in arrays:
        header += struct.pack("<IQ", 10, len(row))
        header += b"".join(struct.pack("<Q", item) for item in row)
    path = tmp_path / "nested.gguf"
    payload = header + bytes((-len(header)) % 32)
    path.write_bytes(payload)
    proc = subprocess.run([str(BIN), "inspect", str(path)], capture_output=True,
                          timeout=120, check=False)
    assert proc.returncode == 0, proc.stderr

    def displayed(seq, items):
        fields = [str(x) for x in seq[:items]]
        if len(seq) > items:
            fields.append(f"... ({len(seq)} items)")
        return "[" + ", ".join(fields) + "]"

    expected = "[" + ", ".join(displayed(row, 8) for row in arrays[:8])
    expected += f", ... ({len(arrays)} items)]"
    line, = [line for line in proc.stdout.splitlines()
             if line.startswith(b"  " + key + b" ")]
    assert line[len(key)+2:].strip() == expected.encode("ascii")
    assert path.read_bytes() == payload


def _inert_header_only_fixture(architecture: bytes, *, tensors: int = 26) -> bytes:
    def string(value: bytes) -> bytes:
        return struct.pack("<Q", len(value)) + value

    header = (b"GGUF" + struct.pack("<IQQ", 3, tensors, 2)
              + string(b"general.architecture") + struct.pack("<I", 8)
              + string(architecture)
              + string(b"fixture.count") + struct.pack("<II", 4, tensors))
    # Independent one-float tensor records, in descending descriptor order
    # with ascending aligned offsets and explicit padding gaps.
    for i in range(tensors):
        header += string(f"fixture.{tensors - i - 1:02d}".encode())
        header += struct.pack("<IQIQ", 1, 1, 0, i * 32)
    payload = bytes((tensors - 1) * 32 + 4) if tensors else b""
    return header + bytes((-len(header)) % 32) + payload


@pytest.mark.parametrize("all_rows", [False, True])
def test_inspect_header_only_reports_incomplete_model(tmp_path, all_rows):
    path = tmp_path / "header_only.gguf"
    original = _inert_header_only_fixture(b"prometheus")
    path.write_bytes(original)
    flags = ["--all"] if all_rows else []
    ordinary = run("inspect", str(path), *flags)
    assert ordinary.returncode != 0
    assert "GGUF is missing required prometheus.* hyper-parameters" in ordinary.stderr
    report = run("inspect", str(path), "--header-only", *flags)
    assert report.returncode == 0, report.stderr
    assert report.stdout == ordinary.stdout + "header-only: model-specific checks not run\n"
    assert "hparams   :" not in report.stdout
    assert "residency (" not in report.stdout
    assert "bytes[F32] = 104" in report.stdout
    lines = [line for line in report.stdout.splitlines() if line.startswith('  "fixture.')]
    assert len(lines) == (26 if all_rows else 24)
    assert lines[0].startswith('  "fixture.25"')
    assert lines[-1].startswith('  "fixture.00"' if all_rows else '  "fixture.02"')
    assert ("2 more, use --all" in report.stdout) == (not all_rows)
    assert path.read_bytes() == original


def test_inspect_header_only_preserves_other_architecture_report(tmp_path):
    path = tmp_path / "other.gguf"
    original = _inert_header_only_fixture(b"other", tensors=0)
    path.write_bytes(original)
    ordinary = run("inspect", str(path))
    report = run("inspect", str(path), "--header-only")
    assert ordinary.returncode == report.returncode == 0
    assert report.stdout == ordinary.stdout + "header-only: model-specific checks not run\n"
    assert path.read_bytes() == original


@pytest.mark.parametrize("corruption", ["magic", "extent", "trailing_header"])
def test_inspect_header_only_still_rejects_bad_container(tmp_path, corruption):
    path = tmp_path / "bad_header.gguf"
    original = _inert_header_only_fixture(b"prometheus")
    if corruption == "magic":
        original = b"NOPE" + original[4:]
    elif corruption == "extent":
        original = original[:-1]
    else:
        original = original[:30]
    path.write_bytes(original)
    ordinary = run("inspect", str(path))
    report = run("inspect", str(path), "--header-only")
    assert report.returncode == ordinary.returncode != 0
    assert report.stderr == ordinary.stderr
    assert report.stdout == ordinary.stdout == ""
    assert path.read_bytes() == original
