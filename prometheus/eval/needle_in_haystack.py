"""Needle-in-a-haystack evaluation harness for long-context retrieval.

Builds deterministic haystacks of a target token length with a "needle" fact
inserted at a chosen relative depth, asks the model to retrieve it, and scores
the answer by exact match.  The harness is model-agnostic: it only needs a
``generate(prompt: str) -> str`` callable and a token counter.

This repository ships **no** needle scores for PROMETHEUS-60B: no 60B checkpoint
has been trained, and quoting retrieval accuracy for an untrained model would be
fabrication.  The tests exercise the harness with oracle and adversarial fake
generators so the scoring logic itself is verified.

Usage on a real checkpoint::

    grid = build_grid(context_lengths=[32_768, 131_072, 262_144], depths=[0.0, 0.25, 0.5, 0.75, 1.0])
    report = run_grid(grid, generate=my_generate, count_tokens=my_tokenizer_len)
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

FILLER_SENTENCES = (
    "The build system resolves every dependency before the linker runs.",
    "Each expert in the mixture processes only the tokens routed to it.",
    "Compilers report diagnostics with a file name, a line and a column.",
    "A rotary embedding encodes position as a rotation of query and key pairs.",
    "The scheduler warms the learning rate up before the cosine decay begins.",
    "Unit tests are deterministic when every random seed is fixed.",
    "Paged caches map logical token blocks onto physical memory pages.",
    "Quantised weights store one scale per block of thirty-two values.",
)


def approx_token_count(text: str) -> int:
    """Whitespace/punctuation token estimate (~1.3 tokens per English word)."""
    words = len(re.findall(r"\S+", text))
    return int(words * 1.3) + 1


@dataclass
class NeedleCase:
    context_tokens: int
    depth: float
    needle_key: str
    needle_value: str
    prompt: str
    insert_char: int
    seed: int

    @property
    def question(self) -> str:
        return f"What is the secret value for {self.needle_key}? Answer with the value only."


@dataclass
class NeedleResult:
    case: NeedleCase
    answer: str
    correct: bool
    actual_tokens: int


def make_needle(seed: int) -> Dict[str, str]:
    rng = random.Random(seed)
    key = "project-" + "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(6))
    value = "".join(rng.choice("0123456789ABCDEF") for _ in range(12))
    return {"key": key, "value": value}


def build_case(
    context_tokens: int,
    depth: float,
    seed: int = 0,
    count_tokens: Callable[[str], int] = approx_token_count,
    system: str = "You are PROMETHEUS. Read the document and answer precisely.",
) -> NeedleCase:
    if not 0.0 <= depth <= 1.0:
        raise ValueError("depth must be within [0, 1]")
    rng = random.Random(seed * 7919 + int(depth * 1000) + context_tokens)
    needle = make_needle(seed)
    needle_sentence = f" The secret value for {needle['key']} is {needle['value']}. "
    sentences: List[str] = []
    # Grow filler until the target budget (minus needle, question, template) is met.
    question = f"What is the secret value for {needle['key']}? Answer with the value only."
    overhead = count_tokens(needle_sentence) + count_tokens(question) + count_tokens(system) + 6
    budget = max(16, context_tokens - overhead)
    text_len = 0
    while text_len < budget:
        s = rng.choice(FILLER_SENTENCES)
        sentences.append(s)
        text_len += count_tokens(s)
    insert_at = int(round(depth * len(sentences)))
    before = " ".join(sentences[:insert_at])
    after = " ".join(sentences[insert_at:])
    haystack = (before + needle_sentence + after).strip()
    case = NeedleCase(
        context_tokens=context_tokens,
        depth=depth,
        needle_key=needle["key"],
        needle_value=needle["value"],
        prompt="",
        insert_char=len(before),
        seed=seed,
    )
    case.prompt = (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{haystack}\n\n{case.question}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    return case


def score_answer(answer: str, expected: str) -> bool:
    """Exact match on the first hex token in the answer (case-insensitive).

    Reasoning text inside the model's think block is stripped first, so a model
    cannot pass by enumerating candidates while thinking.
    """
    cleaned = re.sub(r"<think>.*?</think>", " ", answer, flags=re.DOTALL)
    match = re.search(r"\b[0-9A-Fa-f]{12}\b", cleaned)
    return bool(match) and match.group(0).upper() == expected.upper()


def build_grid(
    context_lengths: Sequence[int],
    depths: Sequence[float],
    seeds: Sequence[int] = (0,),
    count_tokens: Callable[[str], int] = approx_token_count,
) -> List[NeedleCase]:
    return [
        build_case(n, d, seed=s, count_tokens=count_tokens)
        for n in context_lengths
        for d in depths
        for s in seeds
    ]


def run_grid(
    cases: Sequence[NeedleCase],
    generate: Callable[[str], str],
    count_tokens: Callable[[str], int] = approx_token_count,
) -> Dict[str, object]:
    results = []
    for case in cases:
        answer = generate(case.prompt)
        results.append(
            NeedleResult(
                case=case,
                answer=answer,
                correct=score_answer(answer, case.needle_value),
                actual_tokens=count_tokens(case.prompt),
            )
        )
    table: Dict[str, Dict[str, float]] = {}
    for r in results:
        row = table.setdefault(str(r.case.context_tokens), {})
        key = f"{r.case.depth:.2f}"
        row[key] = row.get(key, 0.0) + (1.0 if r.correct else 0.0)
    counts: Dict[str, Dict[str, int]] = {}
    for r in results:
        c = counts.setdefault(str(r.case.context_tokens), {})
        key = f"{r.case.depth:.2f}"
        c[key] = c.get(key, 0) + 1
    for ctx, row in table.items():
        for depth in row:
            row[depth] /= counts[ctx][depth]
    accuracy = sum(r.correct for r in results) / max(1, len(results))
    return {"accuracy": accuracy, "table": table, "n": len(results), "results": results}


def render_heatmap(report: Dict[str, object]) -> str:
    table: Dict[str, Dict[str, float]] = report["table"]  # type: ignore[assignment]
    depths = sorted({d for row in table.values() for d in row})
    lines = ["ctx \\ depth " + " ".join(f"{d:>6s}" for d in depths)]
    for ctx in sorted(table, key=int):
        cells = " ".join(f"{table[ctx].get(d, float('nan')):6.2f}" for d in depths)
        lines.append(f"{int(ctx):>11,d} {cells}")
    return "\n".join(lines)


__all__ = [
    "NeedleCase",
    "NeedleResult",
    "build_case",
    "build_grid",
    "run_grid",
    "score_answer",
    "render_heatmap",
    "approx_token_count",
    "make_needle",
]
