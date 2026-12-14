#!/usr/bin/env python3
"""Capture real CLI output from the three components and draw it as a terminal SVG.

The commands are executed for real; their (trimmed) output is stored in
``docs/assets/data/terminal_demo.json`` and rendered to
``docs/assets/figures/terminal_demo.svg``:

1. ``scripts/verify_60b_math.py``: exact parameter accounting (Python);
2. ``prometheus-agent parse``: the Rust stream parser splitting a model turn
   into private reasoning, user text and a structured tool call;
3. ``prometheus-run bench``: the C++ runtime decoding the debug GGUF with the
   VRAM expert cache and second-touch admission.

    python scripts/make_terminal_demo.py            # capture + render (needs the built binaries)
    python scripts/make_terminal_demo.py --render   # re-render from the stored JSON

Without a CUDA device the runtime step falls back to a CPU expert cache.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "assets" / "data" / "terminal_demo.json"
OUT = ROOT / "docs" / "assets" / "figures" / "terminal_demo.svg"

THINK_OPEN, THINK_CLOSE = "<" + "think>", "</" + "think>"  # see CONTRIBUTING.md
EPISODE = (
    "<|im_start|>assistant\n"
    f"{THINK_OPEN}The test fails because add() subtracts.{THINK_CLOSE}"
    "I will fix it."
    '<tool_call>{"name":"patch_file","arguments":{"path":"src/lib.rs","old":"a - b","new":"a + b"}}</tool_call>'
    "<|im_end|>"
)


def _first(*cands: str) -> Path:
    for c in cands:
        p = ROOT / c
        if p.exists():
            return p
    raise SystemExit(f"none of {cands} exists: build the C++ runtime and the Rust agent first")


def _run(cmd: List[str], stdin: str | None = None) -> str:
    proc = subprocess.run(cmd, cwd=ROOT, input=stdin, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd} failed: {proc.stderr or proc.stdout}")
    return proc.stdout


def capture() -> Dict[str, object]:
    run_bin = _first("build/prometheus-run.exe", "build/prometheus-run", "build/Release/prometheus-run.exe")
    agent = _first("agent_rust/target/release/prometheus-agent.exe", "agent_rust/target/release/prometheus-agent",
                   "agent_rust/target/debug/prometheus-agent.exe", "agent_rust/target/debug/prometheus-agent")
    blocks = []

    out = _run([sys.executable, "scripts/verify_60b_math.py"])
    keep = [ln for ln in out.splitlines() if re.match(r"\s*(total|active / token|active incl)", ln) or "PASS" in ln]
    blocks.append({"cmd": "python scripts/verify_60b_math.py", "out": keep})

    out = _run([str(agent), "parse"], stdin=EPISODE)
    blocks.append({"cmd": "prometheus-agent parse < episode.txt", "out": out.strip().splitlines()})

    cuda = "cuda: NVIDIA" in _run([str(run_bin), "info"])
    args = ["bench", "build/debug_q4_0.gguf", "--n", "64", "--expert-cache-mb", "8", "--admit", "second"]
    if cuda:
        args.insert(4, "--cuda-experts")
    out = _run([str(run_bin), *args])
    keep = []
    for ln in out.splitlines():
        if "tok/s" in ln:
            keep.append(ln)
        elif ln.startswith("expert cache"):
            # one long line -> two readable ones
            head, _, tail = ln.partition(": ")
            fields = tail.split()
            keep += [f"{head}:", "  " + " ".join(fields[:5]), "  " + " ".join(fields[5:])]
    blocks.append({"cmd": "prometheus-run " + " ".join(args), "out": keep})
    return {"captured": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "blocks": blocks}


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
BG, BAR, FG, MUTED = "#0D1117", "#161B22", "#E6EDF3", "#8B949E"
GREEN, BLUE, ORANGE, PURPLE, CYAN = "#3FB950", "#58A6FF", "#FFA657", "#D2A8FF", "#79C0FF"
CH, LH, PAD = 7.8, 19.0, 22  # char width, line height, padding (px) for a 13px monospace font


def _color(line: str) -> str:
    if '"type":"think' in line:
        return PURPLE
    if '"type":"tool_call"' in line:
        return ORANGE
    if "PASS" in line or "tok/s" in line:
        return GREEN
    if line.startswith(("total", "active")):
        return CYAN
    return FG


def render(data: Dict[str, object], max_cols: int = 118) -> str:
    lines: List[tuple] = []  # (kind, text)
    for i, b in enumerate(data["blocks"]):
        if i:
            lines.append(("blank", ""))
        lines.append(("cmd", b["cmd"]))
        for ln in b["out"]:
            ln = ln.rstrip()
            lines.append(("out", ln if len(ln) <= max_cols else ln[: max_cols - 1] + "…"))
    cols = max(len(t) + (2 if k == "cmd" else 0) for k, t in lines)
    width = int(PAD * 2 + cols * CH)
    height = int(40 + PAD + len(lines) * LH + PAD + 16)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-label="PROMETHEUS-60B terminal demo">',
        "<title>PROMETHEUS-60B: real CLI output</title>",
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="10" fill="{BG}" stroke="#30363D"/>',
        f'<path d="M0.5 10.5 a10 10 0 0 1 10 -10 h{width - 21} a10 10 0 0 1 10 10 v19.5 h-{width - 1} z" fill="{BAR}"/>',
        '<circle cx="20" cy="15" r="5.5" fill="#FF5F57"/><circle cx="38" cy="15" r="5.5" fill="#FEBC2E"/>'
        '<circle cx="56" cy="15" r="5.5" fill="#28C840"/>',
        f'<text x="{width / 2}" y="19.5" text-anchor="middle" fill="{MUTED}" font-size="12" '
        'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">prometheus-60b — python · rust · c++</text>',
        '<g font-family="ui-monospace,SFMono-Regular,Menlo,Consolas,Liberation Mono,monospace" font-size="13">',
    ]
    y = 40 + PAD
    for kind, text in lines:
        if kind == "cmd":
            svg.append(f'<text x="{PAD}" y="{y}" xml:space="preserve"><tspan fill="{GREEN}">$</tspan>'
                       f'<tspan fill="{BLUE}"> {escape(text)}</tspan></text>')
        elif kind == "out":
            svg.append(f'<text x="{PAD}" y="{y}" fill="{_color(text)}" xml:space="preserve">{escape(text)}</text>')
        y += LH
    svg.append("</g>")
    svg.append(f'<text x="{width - PAD}" y="{height - 12}" text-anchor="end" fill="{MUTED}" font-size="11" '
               'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">'
               f'real output captured {escape(str(data["captured"])[:10])} by scripts/make_terminal_demo.py</text>')
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", action="store_true", help="only re-render from the stored JSON")
    a = ap.parse_args(argv)
    if not a.render:
        DATA.parent.mkdir(parents=True, exist_ok=True)
        DATA.write_text(json.dumps(capture(), indent=1) + "\n", encoding="utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(json.loads(DATA.read_text(encoding="utf-8"))), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
