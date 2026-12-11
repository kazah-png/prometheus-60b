"""Make the repository root importable for `pytest` without installing."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def cfg_60b():
    from prometheus.model.config import PrometheusConfig

    return PrometheusConfig.from_yaml(ROOT / "configs" / "prometheus_60b_a3_5b.yaml")


@pytest.fixture(scope="session")
def cfg_debug():
    from prometheus.model.config import debug_config

    return debug_config()


@pytest.fixture()
def tiny_model(cfg_debug):
    import torch

    from prometheus.model.transformer import PrometheusForCausalLM

    torch.manual_seed(0)
    model = PrometheusForCausalLM(cfg_debug)
    model.eval()
    return model


@pytest.fixture()
def tiny_moe_cfg():
    from prometheus.model.config import PrometheusConfig, RopeConfig

    return PrometheusConfig(
        vocab_size=1024,
        hidden_size=128,
        num_hidden_layers=2,
        num_dense_layers=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        num_routed_experts=16,
        num_shared_experts=2,
        num_experts_per_tok=3,
        moe_intermediate_size=64,
        dense_intermediate_size=256,
        max_position_embeddings=512,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=512),
    )
