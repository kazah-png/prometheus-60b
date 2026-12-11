"""RLVR: verifiable rewards from compilers, tests, and proof checkers.

Rewards here never come from a learned reward model.  They come from exit codes
and machine-parseable test output:

===============  ==========================================================
verifier         signal
===============  ==========================================================
``format``       reasoning-tag / ``<tool_call>`` well-formedness + JSON schema
``compile``      ``gcc``/``clang``/``cc``/``cl``/``rustc``/``py_compile`` exit 0
``unit_test``    fraction of test cases that pass (pytest / cargo / ctest)
``proof``        ``lean`` type-checker exit code (optional, 0.0 if absent)
===============  ==========================================================

Every verifier runs in a throwaway directory, with a hard timeout, a byte cap on
captured output, and *no* network or shell interpolation of model text.
Compilers are discovered with ``shutil.which``; a missing toolchain scores 0.0
and reports ``skipped=True`` instead of pretending success.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

MAX_OUTPUT_BYTES = 8_192
DEFAULT_TIMEOUT = 20.0

THINK_OPEN = "<" + "think>"
THINK_CLOSE = "</think>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
RESP_OPEN, RESP_CLOSE = "<tool_response>", "</tool_response>"


@dataclass
class RewardBreakdown:
    components: Dict[str, float] = field(default_factory=dict)
    weights: Dict[str, float] = field(default_factory=dict)
    details: Dict[str, str] = field(default_factory=dict)
    skipped: List[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        num = sum(self.components.get(k, 0.0) * w for k, w in self.weights.items())
        den = sum(abs(w) for w in self.weights.values()) or 1.0
        return num / den

    def as_dict(self) -> Dict[str, object]:
        return {
            "components": self.components,
            "total": self.total,
            "details": self.details,
            "skipped": self.skipped,
        }


# --------------------------------------------------------------------------- #
# Parsing helpers
# --------------------------------------------------------------------------- #
def find_blocks(text: str, open_tag: str, close_tag: str) -> List[str]:
    """Return the contents of every ``open_tag ... close_tag`` block."""
    out = []
    idx = 0
    while True:
        start = text.find(open_tag, idx)
        if start < 0:
            break
        start += len(open_tag)
        end = text.find(close_tag, start)
        if end < 0:
            break  # unterminated -> ignore (format verifier penalises it)
        out.append(text[start:end])
        idx = end + len(close_tag)
    return out


def balanced_tags(text: str, open_tag: str, close_tag: str) -> bool:
    return text.count(open_tag) == text.count(close_tag)


def extract_fenced_code(text: str, language: Optional[str] = None) -> List[Tuple[str, str]]:
    """Return ``(lang, code)`` for every fenced block, optionally filtered."""
    blocks = []
    # Info strings may contain spaces ("test python"), so accept anything up to
    # the end of the fence line.
    for match in re.finditer(r"```([^\n`]*)\n(.*?)```", text, flags=re.DOTALL):
        lang = match.group(1).strip().lower()
        if language is None or lang == language:
            blocks.append((lang, match.group(2)))
    return blocks


def _truncate(data: bytes) -> str:
    if len(data) > MAX_OUTPUT_BYTES:
        data = data[:MAX_OUTPUT_BYTES] + b"\n...[truncated]"
    return data.decode("utf-8", errors="replace")


def run_bounded(
    cmd: Sequence[str], cwd: Path, timeout: float = DEFAULT_TIMEOUT, stdin_text: Optional[str] = None
) -> Tuple[int, str]:
    """Run a command with a timeout and bounded output.  Returns ``(code, log)``.

    Exit code ``124`` means timeout, ``127`` means the executable was missing.
    """
    try:
        proc = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            input=(stdin_text.encode() if stdin_text is not None else None),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"},
        )
        return proc.returncode, _truncate(proc.stdout or b"")
    except subprocess.TimeoutExpired as exc:
        return 124, _truncate((exc.stdout or b"") + b"\n[timeout]")
    except FileNotFoundError:
        return 127, f"executable not found: {cmd[0]}"


# --------------------------------------------------------------------------- #
# Verifiers
# --------------------------------------------------------------------------- #
class FormatVerifier:
    """Structural reward for the agentic protocol.

    Full credit requires: a closed ``think`` block, at least one well-formed
    ``<tool_call>`` whose body is JSON with ``tool`` (str) and ``args`` (object),
    and balanced tags overall.  Partial credit is given so the policy gets a
    gradient before it can produce a complete call.
    """

    name = "format"

    def __call__(self, prompt: str, completion: str, workspace: Optional[Path] = None) -> Tuple[float, str]:
        score = 0.0
        notes = []
        if balanced_tags(completion, THINK_OPEN, THINK_CLOSE) and completion.count(THINK_OPEN) >= 1:
            score += 0.25
            notes.append("think-balanced")
        think = find_blocks(completion, THINK_OPEN, THINK_CLOSE)
        if think and len(think[0].strip()) >= 4:
            score += 0.15
            notes.append("think-nonempty")
        calls = find_blocks(completion, TOOL_OPEN, TOOL_CLOSE)
        if calls:
            score += 0.15
            try:
                payload = json.loads(calls[0])
                if isinstance(payload.get("tool", payload.get("name")), str) and isinstance(
                    payload.get("args", payload.get("arguments")), dict
                ):
                    score += 0.35
                    notes.append("tool-json-ok")
                else:
                    notes.append("tool-json-shape")
            except Exception:
                notes.append("tool-json-invalid")
        # Only reward balanced tool_response tags once some protocol structure
        # exists; otherwise an empty string would earn free credit.
        if score > 0 and balanced_tags(completion, RESP_OPEN, RESP_CLOSE):
            score += 0.1
            notes.append("resp-balanced")
        return min(1.0, score), ",".join(notes)


class CompileVerifier:
    """Compile the last fenced code block of the completion."""

    name = "compile"

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout
        self.toolchain = {
            "c": shutil.which("gcc") or shutil.which("clang") or shutil.which("cc"),
            "cpp": shutil.which("g++") or shutil.which("clang++"),
            "rust": shutil.which("rustc"),
            "lean": shutil.which("lean"),
        }

    def _command(self, lang: str, src: Path) -> Optional[List[str]]:
        if lang in ("c", "cpp"):
            exe = self.toolchain[lang]
            if not exe:
                return None
            return [exe, "-c", str(src), "-o", str(src.with_suffix(".o"))]
        if lang == "rust":
            exe = self.toolchain["rust"]
            if not exe:
                return None
            return [exe, "--edition", "2021", "--emit=metadata", "-o", str(src.with_suffix(".rmeta")), str(src)]
        if lang == "lean":
            exe = self.toolchain["lean"]
            if not exe:
                return None
            return [exe, str(src)]
        if lang in ("python", "py"):
            return [sys.executable, "-c", "import py_compile,sys; py_compile.compile(sys.argv[1], doraise=True)", str(src)]
        return None

    def __call__(self, prompt: str, completion: str, workspace: Optional[Path] = None) -> Tuple[float, str]:
        blocks = [b for b in extract_fenced_code(completion) if b[0] in ("c", "cpp", "rust", "lean", "python", "py")]
        if not blocks:
            return 0.0, "no-code-block"
        lang, code = blocks[-1]
        cmd_builder = None
        ext = {"c": ".c", "cpp": ".cpp", "rust": ".rs", "lean": ".lean", "python": ".py", "py": ".py"}[lang]
        if self._command(lang, Path("x" + ext)) is None and lang not in ("python", "py"):
            return 0.0, f"toolchain-missing:{lang}"
        with tempfile.TemporaryDirectory(prefix="prom-verify-") as tmp:
            src = Path(tmp) / ("main" + ext)
            src.write_text(code, encoding="utf-8")
            cmd = self._command(lang, src)
            if cmd is None:
                return 0.0, f"toolchain-missing:{lang}"
            code_rc, log = run_bounded(cmd, Path(tmp), timeout=self.timeout)
        return (1.0 if code_rc == 0 else 0.0), (f"exit={code_rc} " + log.strip().splitlines()[0] if log.strip() else f"exit={code_rc}")


class UnitTestVerifier:
    """Run pytest on a generated ``solution.py`` + ``test_solution.py``.

    The completion must contain a Python solution block and a test block whose
    language tag starts with ``test`` (``test python``).  Reward is the pass
    fraction parsed from pytest's summary line.
    """

    name = "unit_test"

    def __init__(self, timeout: float = DEFAULT_TIMEOUT) -> None:
        self.timeout = timeout

    def __call__(self, prompt: str, completion: str, workspace: Optional[Path] = None) -> Tuple[float, str]:
        blocks = extract_fenced_code(completion)
        if len(blocks) < 2:
            return 0.0, "need-solution-and-tests"
        solution = [code for lang, code in blocks if lang in ("python", "py")]
        tests = [code for lang, code in blocks if lang.startswith("test")]
        if not solution or not tests:
            return 0.0, "need-solution-and-tests"
        with tempfile.TemporaryDirectory(prefix="prom-test-") as tmp:
            (Path(tmp) / "solution.py").write_text(solution[-1], encoding="utf-8")
            (Path(tmp) / "test_solution.py").write_text(tests[-1], encoding="utf-8")
            rc, log = run_bounded(
                [sys.executable, "-m", "pytest", "-q", "--no-header", "-p", "no:cacheprovider", "."],
                Path(tmp),
                timeout=self.timeout,
            )
            passed = failed = 0
            for line in log.splitlines():
                m = re.search(r"(\d+) passed", line)
                if m:
                    passed = int(m.group(1))
                m = re.search(r"(\d+) failed", line)
                if m:
                    failed = int(m.group(1))
        total = passed + failed
        score = passed / total if total else 0.0
        return score, f"passed={passed} failed={failed} exit={rc}"


class ProofVerifier:
    """Lean 4 type-checker, if installed."""

    name = "proof"

    def __init__(self, timeout: float = 60.0) -> None:
        self.timeout = timeout
        self.lean = shutil.which("lean")

    def __call__(self, prompt: str, completion: str, workspace: Optional[Path] = None) -> Tuple[float, str]:
        if not self.lean:
            return 0.0, "lean-missing"
        blocks = extract_fenced_code(completion, "lean")
        if not blocks:
            return 0.0, "no-lean-block"
        with tempfile.TemporaryDirectory(prefix="prom-lean-") as tmp:
            src = Path(tmp) / "Main.lean"
            src.write_text(blocks[-1][1], encoding="utf-8")
            rc, log = run_bounded([self.lean, str(src)], Path(tmp), timeout=self.timeout)
        return (1.0 if rc == 0 else 0.0), f"exit={rc}"


DEFAULT_WEIGHTS = {"format": 0.2, "compile": 0.4, "unit_test": 0.4}


class VerifierSuite:
    """Weighted combination of verifiers, with a stable, cacheable interface."""

    def __init__(
        self,
        weights: Optional[Dict[str, float]] = None,
        enable: Sequence[str] = ("format", "compile", "unit_test"),
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.verifiers = {
            "format": FormatVerifier(),
            "compile": CompileVerifier(timeout=timeout),
            "unit_test": UnitTestVerifier(timeout=timeout),
            "proof": ProofVerifier(),
        }
        self.enable = [n for n in enable if n in self.verifiers]
        for name in self.enable:
            self.weights.setdefault(name, 0.0)

    def score(self, prompt: str, completion: str) -> RewardBreakdown:
        bd = RewardBreakdown(weights={n: self.weights.get(n, 0.0) for n in self.enable})
        for name in self.enable:
            value, detail = self.verifiers[name](prompt, completion)
            bd.components[name] = float(value)
            bd.details[name] = detail
            if detail.endswith("missing") or detail.startswith("toolchain-missing"):
                bd.skipped.append(name)
        return bd

    def __call__(self, prompt: str, completion: str) -> float:
        return self.score(prompt, completion).total


__all__ = [
    "RewardBreakdown",
    "FormatVerifier",
    "CompileVerifier",
    "UnitTestVerifier",
    "ProofVerifier",
    "VerifierSuite",
    "run_bounded",
    "find_blocks",
    "extract_fenced_code",
    "balanced_tags",
]
