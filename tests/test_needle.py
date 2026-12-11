"""Needle-in-a-haystack harness: construction and scoring (no fake model scores)."""

from __future__ import annotations

import re

import pytest

from prometheus.eval.needle_in_haystack import (
    approx_token_count,
    build_case,
    build_grid,
    render_heatmap,
    run_grid,
    score_answer,
)
from prometheus.training.verifiers import THINK_CLOSE, THINK_OPEN


def test_case_hits_requested_length():
    for n in (512, 4096, 16384):
        case = build_case(n, 0.5, seed=1)
        got = approx_token_count(case.prompt)
        assert 0.9 * n < got < 1.1 * n, (n, got)


@pytest.mark.parametrize("depth", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_needle_position_tracks_depth(depth):
    case = build_case(4096, depth, seed=3)
    rel = case.prompt.find(case.needle_value) / len(case.prompt)
    assert abs(rel - depth) < 0.08, (depth, rel)


def test_cases_are_deterministic():
    a = build_case(2048, 0.3, seed=9)
    b = build_case(2048, 0.3, seed=9)
    assert a.prompt == b.prompt
    assert a.needle_value == b.needle_value


def test_prompt_uses_chat_template():
    case = build_case(256, 0.5)
    assert case.prompt.startswith("<|im_start|>system\n")
    assert case.prompt.endswith("<|im_start|>assistant\n")


def test_scoring_strips_reasoning_block():
    expected = "0123456789AB"
    assert score_answer(expected, expected)
    assert score_answer("The value is 0123456789ab.", expected)
    cheating = THINK_OPEN + "maybe 0123456789AB or FFFFFFFFFFFF" + THINK_CLOSE + " I do not know"
    assert not score_answer(cheating, expected)
    assert not score_answer("FFFFFFFFFFFF", expected)


def test_run_grid_with_oracle_and_blind_generators():
    grid = build_grid([512, 1024], [0.0, 0.5, 1.0], seeds=(0, 1))

    def oracle(prompt: str) -> str:
        m = re.search(r"secret value for \S+ is ([0-9A-F]{12})", prompt)
        return m.group(1) if m else ""

    perfect = run_grid(grid, oracle)
    assert perfect["accuracy"] == 1.0
    assert perfect["n"] == 12
    blind = run_grid(grid, lambda p: "000000000000")
    assert blind["accuracy"] == 0.0
    heat = render_heatmap(perfect)
    assert "1,024" in heat and "1.00" in heat


def test_invalid_depth_rejected():
    with pytest.raises(ValueError):
        build_case(512, 1.5)
