"""Quantisation and export for PROMETHEUS-60B.

* ``quantize_gguf``    - GGUF v3 writer/reader and Q8_0 / Q4_0 block codecs (bit-compatible with ggml).
* ``awq_calibration``  - activation-aware weight scaling search before low-bit quantisation.

Submodules are imported lazily (``from prometheus.quantization import <name>``) so that
importing the package never pulls in optional heavy dependencies.
"""

__all__ = ['quantize_gguf', 'awq_calibration']
