"""Evaluation utilities for PROMETHEUS-60B.

* ``parameter_audit``    - exact analytical + meta-device parameter accounting (60B total / 3.5B active).
* ``needle_in_haystack`` - long-context retrieval harness (needle grid, scoring, heatmap).

Submodules are imported lazily (``from prometheus.eval import <name>``) so that
importing the package never pulls in optional heavy dependencies.
"""

__all__ = ['parameter_audit', 'needle_in_haystack']
