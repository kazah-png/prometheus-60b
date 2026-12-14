#!/usr/bin/env python3
"""Run the C++ runtime benchmarks and store the raw results as JSON.

The README figures that show runtime numbers (kernel bandwidth, expert-cache
admission) are drawn by ``scripts/make_figures.py`` from the file this script
writes, so every plotted value traces back to a command executed on a named
host.  Benchmarks are repeated and min / median / max are recorded, because
background load on a desktop machine moves them by tens of percent.

    python scripts/collect_runtime_measurements.py --repeats 5
    python scripts/collect_runtime_measurements.py --no-cuda       # CPU-only host

Requires ``build/prometheus-run`` and ``build/debug_q4_0.gguf``
(``make build-cpp export-gguf``).  CUDA runs need an NVIDIA driver and NVRTC
(``PROMETHEUS_NVRTC``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import re
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "data" / "runtime_measurements.json"


def find_binary() -> Path:
    for cand in ("build/prometheus-run.exe", "build/prometheus-run", "build/Release/prometheus-run.exe"):
        p = ROOT / cand
        if p.exists():
            return p
    raise SystemExit("prometheus-run not found: build it first (make build-cpp)")


def run(binary: Path, *args: str, timeout: float = 300.0) -> str:
    proc = subprocess.run([str(binary), *args], cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed ({proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}")
    return proc.stdout


def grab(pattern: str, text: str) -> float:
    m = re.search(pattern, text)
    if not m:
        raise RuntimeError(f"pattern {pattern!r} not found in:\n{text}")
    return float(m.group(1))


def summary(values: List[float]) -> Dict[str, object]:
    return {"min": min(values), "median": statistics.median(values), "max": max(values), "runs": values}


def collect(repeats: int, cuda: bool, model: Path, steps: int) -> Dict[str, object]:
    binary = find_binary()
    # Drop local filesystem paths (they leak user names) from the published host info.
    info = re.sub(r"via .*$", "via NVRTC", run(binary, "info"), flags=re.M)
    result: Dict[str, object] = {
        "collected": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(), "processor": platform.processor(), "runtime_info": info.strip()},
        "repeats": repeats,
        "commands": {},
    }
    cpu = [grab(r"([\d.]+) GB/s", run(binary, "bench-kernels", "--mb", "256")) for _ in range(repeats)]
    result["cpu_q4_0_gemv_gbps"] = summary(cpu)
    result["commands"]["cpu_q4_0_gemv_gbps"] = "prometheus-run bench-kernels --mb 256"

    if cuda:
        gemv, pinned, pageable = [], [], []
        for _ in range(repeats):
            out = run(binary, "bench-cuda", "--mb", "256")
            gemv.append(grab(r"Q4_0 GEMV\s*:.*?([\d.]+) GB/s", out))
            pinned.append(grab(r"H2D pinned\s*:\s*([\d.]+)", out))
            pageable.append(grab(r"H2D pageable\s*:\s*([\d.]+)", out))
        result["gpu_q4_0_gemv_gbps"] = summary(gemv)
        result["h2d_pinned_gbps"] = summary(pinned)
        result["h2d_pageable_gbps"] = summary(pageable)
        result["commands"]["gpu"] = "prometheus-run bench-cuda --mb 256"

        cache: Dict[str, Dict[str, object]] = {}
        for mb in (8, 32):
            for admit in ("always", "second"):
                args = ["bench", str(model), "--n", str(steps), "--cuda-experts", "--expert-cache-mb", str(mb),
                        "--admit", admit]
                out = run(binary, *args)
                cache[f"{mb}MiB/{admit}"] = {
                    "budget_mib": mb,
                    "admit": admit,
                    "uploaded_mib": grab(r"uploaded=([\d.]+) MiB", out),
                    "evictions": grab(r"evictions=(\d+)", out),
                    "deferred": grab(r"deferred=(\d+)", out),
                    "hit_rate": grab(r"hit_rate=([\d.]+)", out),
                    "tok_per_s": grab(r"([\d.]+) tok/s", out),
                    "command": "prometheus-run " + " ".join(args),
                }
        result["expert_cache"] = cache
    return result


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--model", default="build/debug_q4_0.gguf")
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    data = collect(a.repeats, not a.no_cuda, Path(a.model), a.steps)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
