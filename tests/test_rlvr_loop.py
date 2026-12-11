"""RLVR: verifier contracts, GRPO maths, and an end-to-end learning run."""

from __future__ import annotations

import math

import pytest
import torch

from prometheus.model.config import PrometheusConfig, RopeConfig
from prometheus.model.transformer import PrometheusForCausalLM
from prometheus.training.rlvr_grpo import (
    GRPOConfig,
    GRPOTrainer,
    ModelPolicy,
    compute_group_advantages,
    grpo_clip_loss,
    summarize,
)
from prometheus.training.verifiers import (
    THINK_CLOSE,
    THINK_OPEN,
    CompileVerifier,
    FormatVerifier,
    UnitTestVerifier,
    VerifierSuite,
    balanced_tags,
    extract_fenced_code,
    find_blocks,
)


# --------------------------------------------------------------------------- #
# Verifiers
# --------------------------------------------------------------------------- #
GOOD = (
    THINK_OPEN + "3+4=7 so the answer is 7." + THINK_CLOSE + "\n"
    '<tool_call>{"tool": "write_file", "args": {"path": "a.py", "content": "print(7)"}}</tool_call>'
)


def test_format_verifier_full_credit():
    score, detail = FormatVerifier()(prompt="", completion=GOOD)
    assert score == pytest.approx(1.0), detail


def test_format_verifier_penalises_missing_think():
    score, _ = FormatVerifier()("", '<tool_call>{"tool": "x", "args": {}}</tool_call>')
    assert 0.0 < score < 1.0


def test_format_verifier_rejects_bad_json():
    score, detail = FormatVerifier()("", THINK_OPEN + "hi" + THINK_CLOSE + "<tool_call>{not json}</tool_call>")
    assert "tool-json-invalid" in detail
    assert score < 0.6


def test_format_verifier_unbalanced_tags():
    assert not balanced_tags(THINK_OPEN + "a", THINK_OPEN, THINK_CLOSE)
    score, _ = FormatVerifier()("", THINK_OPEN + "a")
    assert score == 0.0


def test_find_blocks_ignores_unterminated():
    text = "1 <a>x</a> 2 <a>unterminated"
    assert find_blocks(text, "<a>", "</a>") == ["x"]


def test_extract_fenced_code():
    text = "```python\nprint(1)\n```\n```c\nint main(){return 0;}\n```"
    blocks = extract_fenced_code(text)
    assert [b[0] for b in blocks] == ["python", "c"]
    assert extract_fenced_code(text, "c")[0][1].strip() == "int main(){return 0;}"


def test_compile_verifier_accepts_valid_python():
    score, detail = CompileVerifier()("", "```python\nx = 1 + 1\n```")
    assert score == 1.0, detail


def test_compile_verifier_rejects_syntax_error():
    score, detail = CompileVerifier()("", "```python\ndef f(:\n```")
    assert score == 0.0
    assert "exit=" in detail


def test_compile_verifier_reports_missing_toolchain():
    verifier = CompileVerifier()
    verifier.toolchain["rust"] = None
    score, detail = verifier("", "```rust\nfn main() {}\n```")
    assert score == 0.0
    assert detail.startswith("toolchain-missing")


def test_unit_test_verifier_pass_and_fail():
    good = (
        "```python\ndef add(a, b):\n    return a + b\n```\n"
        "```test python\nfrom solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n```"
    )
    bad = (
        "```python\ndef add(a, b):\n    return a - b\n```\n"
        "```test python\nfrom solution import add\n\ndef test_add():\n    assert add(2, 3) == 5\n```"
    )
    v = UnitTestVerifier()
    assert v("", good)[0] == pytest.approx(1.0)
    assert v("", bad)[0] == pytest.approx(0.0)


def test_verifier_suite_weights_and_skips():
    suite = VerifierSuite(enable=("format", "compile"), weights={"format": 1.0, "compile": 3.0})
    bd = suite.score("", GOOD + "\n```python\nprint('ok')\n```")
    assert set(bd.components) == {"format", "compile"}
    assert bd.total == pytest.approx((1.0 * 1.0 + 1.0 * 3.0) / 4.0)


# --------------------------------------------------------------------------- #
# GRPO maths
# --------------------------------------------------------------------------- #
def test_group_advantages_are_normalised():
    r = torch.tensor([0.0, 1.0, 0.5, 0.3])
    adv = compute_group_advantages(r)
    assert adv.mean().abs() < 1e-5
    # std is (std / (std + eps)), i.e. 1 - O(eps / std)
    assert adv.std(unbiased=False) == pytest.approx(1.0, rel=1e-3)


def test_zero_variance_group_has_no_advantage():
    adv = compute_group_advantages(torch.ones(8))
    assert torch.all(adv == 0)


def test_clip_loss_matches_unclipped_when_ratio_is_one():
    logp = torch.full((4, 3), -1.0)
    old = logp.clone()
    adv = torch.tensor([1.0, -1.0, 0.0, 2.0])
    mask = torch.ones(4, 3)
    loss, stats = grpo_clip_loss(logp, old, None, adv, mask, clip_ratio=0.2, kl_coeff=0.0)
    expected = -(adv).mean()  # ratio == 1 for every token
    assert loss.item() == pytest.approx(expected.item(), rel=1e-5)
    assert stats["clip_fraction"] == 0.0
    assert stats["kl"] == 0.0


def test_clip_binds_on_large_ratio():
    logp = torch.log(torch.tensor([[3.0]]))
    old = torch.log(torch.tensor([[1.0]]))
    adv = torch.tensor([1.0])
    mask = torch.ones(1, 1)
    loss, stats = grpo_clip_loss(logp, old, None, adv, mask, clip_ratio=0.2, kl_coeff=0.0)
    # min(3.0*A, 1.2*A) = 1.2 -> loss = -1.2
    assert loss.item() == pytest.approx(-1.2, rel=1e-5)
    assert stats["clip_fraction"] == 1.0


def test_kl_penalty_is_zero_for_identical_policies_and_positive_otherwise():
    logp = torch.log(torch.tensor([[0.5, 0.5]]))
    mask = torch.ones(1, 2)
    adv = torch.zeros(1)
    _, stats_same = grpo_clip_loss(logp, logp, logp.clone(), adv, mask, kl_coeff=0.1)
    assert stats_same["kl"] == pytest.approx(0.0, abs=1e-6)
    ref = torch.log(torch.tensor([[0.9, 0.1]]))
    _, stats_diff = grpo_clip_loss(logp, logp, ref, adv, mask, kl_coeff=0.1)
    assert stats_diff["kl"] > 0


def test_mask_excludes_padding_from_loss():
    logp = torch.tensor([[-1.0, -1.0, -1.0]])
    old = logp.clone()
    adv = torch.tensor([1.0])
    mask = torch.tensor([[1.0, 1.0, 0.0]])
    loss, stats = grpo_clip_loss(logp, old, None, adv, mask, kl_coeff=0.0)
    assert stats["tokens"] == 2.0
    assert loss.item() == pytest.approx(-1.0)


# --------------------------------------------------------------------------- #
# End-to-end tiny LM run
# --------------------------------------------------------------------------- #
def tiny_lm_config() -> PrometheusConfig:
    return PrometheusConfig(
        vocab_size=16,
        hidden_size=64,
        num_hidden_layers=2,
        num_dense_layers=0,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        num_routed_experts=4,
        num_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        dense_intermediate_size=64,
        max_position_embeddings=64,
        rope=RopeConfig(theta=10_000.0, scaling="none", factor=1.0, original_max_position_embeddings=64),
    )


def arithmetic_reward(prompt: str, completion: str) -> float:
    """Verifiable reward: the first emitted token must equal a+b (mod 16)."""
    a, b = (int(x) for x in prompt.split("+"))
    target = (a + b) % 16
    if not completion:
        return 0.0
    return 1.0 if ord(completion[0]) - 48 == target else 0.0


def test_grpo_learns_a_verifiable_arithmetic_task():
    torch.manual_seed(0)
    model = PrometheusForCausalLM(tiny_lm_config())
    policy = ModelPolicy(model, decode=lambda ids: "".join(chr(48 + i) for i in ids))
    cfg = GRPOConfig(group_size=24, max_new_tokens=1, temperature=1.2, lr=3e-3, seed=1, kl_coeff=0.0)
    trainer = GRPOTrainer(policy, arithmetic_reward, cfg)

    prompts = []
    for a, b in [(1, 2), (3, 4), (5, 1), (2, 2)]:
        ids = torch.tensor([a, b])
        prompts.append((ids, f"{a}+{b}"))

    history = trainer.train(prompts, steps=40)
    summary = summarize(history, window=8)
    # Measured locally: ~0.18 -> ~0.96 (first vs last 8-step window).  The
    # threshold leaves headroom for cross-platform numeric drift.
    assert summary["last_window_reward"] > summary["first_window_reward"] + 0.3, summary
    assert summary["last_window_reward"] > 0.6, summary
    assert all(math.isfinite(h["loss"]) for h in history)
    assert history[-1]["unique_completions"] > 1


def test_grpo_updates_moe_load_statistics():
    torch.manual_seed(0)
    model = PrometheusForCausalLM(tiny_lm_config())
    model.train()
    policy = ModelPolicy(model, decode=lambda ids: "".join(chr(48 + i) for i in ids))
    trainer = GRPOTrainer(policy, lambda p, c: 0.0, GRPOConfig(group_size=4, max_new_tokens=2, lr=1e-3))
    prompts = [(torch.tensor([1, 2]), "1+2")]
    trainer.step(prompts)
    for layer in model.model.layers:
        if hasattr(layer.mlp, "gate"):
            assert layer.mlp.gate.update_count.item() == 1


def test_groups_with_different_completion_lengths_and_zero_variance_metric():
    """Regression: padding was per group, so groups of different length broke torch.stack."""

    class FixedLengthPolicy(ModelPolicy):
        def sample(self, prompt_ids, n, temperature, max_new_tokens, seed=0):
            # prompt 0 -> 1-token completions, prompt 1 -> 3-token completions
            length = 1 if int(prompt_ids[0]) == 1 else 3
            return [[(i + k) % 16 for k in range(length)] for i in range(n)]

    torch.manual_seed(0)
    model = PrometheusForCausalLM(tiny_lm_config())
    policy = FixedLengthPolicy(model, decode=lambda ids: "".join(chr(48 + i) for i in ids))
    # constant reward for prompt "1+2" (zero variance), varying reward for "3+4"
    reward = lambda p, c: 1.0 if p == "1+2" else float(c[0] == "7")
    trainer = GRPOTrainer(policy, reward, GRPOConfig(group_size=8, max_new_tokens=3, lr=1e-3))
    metrics = trainer.step([(torch.tensor([1, 2]), "1+2"), (torch.tensor([3, 4]), "3+4")])
    assert math.isfinite(metrics["loss"])
    assert metrics["zero_variance_groups"] == 1.0
    assert metrics["zero_variance_fraction"] == 0.5
    # only the 3-token group's tokens + the 1-token group's single token count
    assert metrics["tokens"] == 8 * 1 + 8 * 3


def test_frozen_reference_policy_reports_kl():
    torch.manual_seed(0)
    model = PrometheusForCausalLM(tiny_lm_config())
    from prometheus.training.rlvr_grpo import FrozenPolicy

    policy = ModelPolicy(model, decode=lambda ids: "".join(chr(48 + i) for i in ids))
    ref = FrozenPolicy(model)
    trainer = GRPOTrainer(
        policy,
        lambda p, c: 1.0,
        GRPOConfig(group_size=4, max_new_tokens=1, lr=1e-2, kl_coeff=0.5),
        reference=ref,
    )
    metrics = trainer.step([(torch.tensor([3, 4]), "3+4")])
    assert metrics["kl"] >= 0.0
    assert "clip_fraction" in metrics
