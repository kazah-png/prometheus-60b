"""PROMETHEUS-60B: sparse MoE agentic coding & reasoning engine.

Public surface kept intentionally small; import submodules explicitly.
"""
from .model.config import PrometheusConfig, RopeConfig, debug_config, load_config

__version__ = "0.2.0"
__all__ = ["PrometheusConfig", "RopeConfig", "debug_config", "load_config", "__version__"]
