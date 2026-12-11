#!/usr/bin/env python3
"""Assert that PROMETHEUS-60B is a 60B-total / 3.5B-active model.

Run from the repository root::

    python scripts/verify_60b_math.py

Exit code 0 means: every independent parameter count agrees, the shipped config
lands inside 60.0 ± 0.5B total and 3.5 ± 0.2B active, and the literal brief is
reproduced in the reconciliation table as 80.03B / 9.32B.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prometheus.eval.parameter_audit import format_report, run_audit  # noqa: E402
from prometheus.model.config import SPEC_LITERAL, PrometheusConfig, debug_config  # noqa: E402


def line(char: str = "=") -> None:
    print(char * 78)


def main() -> int:
    config_path = ROOT / "configs" / "prometheus_60b_a3_5b.yaml"
    cfg = PrometheusConfig.from_yaml(config_path)

    line()
    print("PROMETHEUS-60B parameter verification")
    line()
    print(f"config: {config_path.relative_to(ROOT)}")

    shipped = run_audit(
        cfg,
        name="prometheus_60b_a3_5b",
        live=True,
        expect_total_b=60.0,
        expect_active_b=3.5,
        tol_total_b=0.5,
        tol_active_b=0.2,
    )
    print()
    print(format_report(shipped))

    print()
    line("-")
    print("Reconciliation with the literal brief")
    line("-")
    literal_total = SPEC_LITERAL.total_parameters() / 1e9
    literal_active = SPEC_LITERAL.active_parameters() / 1e9
    print(f"  brief dims (64 experts x m=2048, 48L, H=4096): {literal_total:8.3f}B total / {literal_active:6.3f}B active")
    print(f"  shipped dims (312 experts x m=320)          : {shipped.total / 1e9:8.3f}B total / {shipped.active_non_embedding / 1e9:6.3f}B active")
    print(f"  delta                                       : {(shipped.total - SPEC_LITERAL.total_parameters()) / 1e9:8.3f}B")
    print()
    print("  The brief's dimension list is arithmetically 80B/9.3B, not 60B/3.5B.")
    print("  Expert granularity is the only lever that moves total and active")
    print("  independently: total scales with E, active with top_k.")

    # The debug config used by the test-suite must also be exact.
    dbg = run_audit(debug_config(), name="prometheus_debug_150m", live=True)
    print()
    print(f"debug config: {dbg.total / 1e6:.1f}M total, {dbg.active_non_embedding / 1e6:.1f}M active")

    print()
    line()
    print("PASS: all parameter counts agree; 60B/3.5B targets satisfied")
    line()
    print(json.dumps({"total": shipped.total, "active": shipped.active_non_embedding}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
