# RLVR methodology: GRPO with verifiable rewards

PROMETHEUS-60B is post-trained for coding and reasoning with **reinforcement
learning from verifiable rewards** (RLVR):

- every reward is computed by a deterministic program (a compiler, a test
  runner, a proof checker or a schema validator);
- no learned reward model or critic is involved;
- the policy optimiser is **GRPO** (Group Relative Policy Optimisation).

Code: `prometheus/training/verifiers.py` (rewards),
`prometheus/training/rlvr_grpo.py` (GRPO), `agent_rust/src/verifier.rs` (the
same idea inside the agent loop). Tests: `tests/test_rlvr_loop.py` and
`agent_rust/tests/agent_loop.rs`.

## 1. Episode format

A completion is ChatML with structured spans:

```text
<|im_start|>assistant
<think> … private reasoning … </think>
<tool_call>{"name": "write_file", "arguments": {"path": "src/lib.rs", "content": "…"}}</tool_call>
<|im_end|>
<|im_start|>tool
<tool_response>{"ok": true, …}</tool_response>
<|im_end|>
…
```

For single-turn code tasks, the code answer is the last fenced block. Unit
tests travel with the prompt in a fenced block tagged `test python`.

## 2. Verifiers

| verifier | signal | value | when the toolchain is missing |
|---|---|---|---|
| `format` | balanced reasoning tags, well-formed `tool_call` JSON with `name` + `arguments`, balanced `tool_response` | 0…1 (partial credit per property) | n/a |
| `compile` | last fenced block compiles: `gcc`/`clang`/`cc`/`cl` (C/C++), `rustc` (Rust), `py_compile` (Python) | 1 if exit 0, else 0 | 0, marked `skipped` |
| `unit_test` | `pytest` on `solution.py` + `test_solution.py` | passed / total | 0, marked `skipped` |
| `proof` (optional) | `lean` type-checks the block | 1 if exit 0, else 0 | 0, marked `skipped` |

Default weights are `format 0.2, compile 0.4, unit_test 0.4`, and the total is
normalised by the sum of |weights|.

Safety and determinism properties, all tested:

- Every verifier runs in a fresh temporary directory, with a hard timeout
  (20 s by default) and an 8 KiB cap on captured output.
- Commands are argument vectors. Model text is never interpolated into a
  shell.
- A missing compiler is **never** a pass. It scores 0 and appears in
  `RewardBreakdown.skipped`, so a run on a misconfigured worker cannot inflate
  rewards.
- The format reward requires protocol structure before giving credit for
  balanced response tags. An empty completion earns nothing.

## 3. GRPO objective

For each prompt `q`, sample `G` completions `o_1 … o_G` from the current
policy and score them with the verifiers (`r_i`). The advantage is
**group-normalised**, so no value network is needed:

```
A_i = (r_i − mean(r)) / (std(r) + ε)
```

The loss is a per-token PPO-clipped surrogate with a k3 KL penalty to a frozen
reference policy. It is averaged over completion tokens only, since a mask
removes the prompt and padding:

```
ratio_t = exp(log π(o_t) − log π_old(o_t))
L_t     = −min(ratio_t · A, clip(ratio_t, 1−c, 1+c) · A) + β · KL_t
KL_t    = exp(ref_t − logp_t) − (ref_t − logp_t) − 1          (k3, always ≥ 0)
```

| hyper-parameter | config key | production (`training_fsdp_ep.yaml`) |
|---|---|---|
| group size G | `group_size` | 8 |
| clip c | `clip_ratio` | 0.2 |
| KL β | `kl_coeff` | 0.04 |
| max new tokens | `max_new_tokens` | 1,024 |
| temperature | `temperature` | 1.0 |

Implementation details:

- A group whose rewards all match has zero advantage and contributes no
  policy gradient. It is counted and reported, not skipped silently.
- Gradients are clipped (`grad_clip`). After every step the trainer applies
  the aux-loss-free router-bias update, so MoE balancing keeps working during
  RL (tested).
- Each step reports these metrics: mean reward, reward std, clip fraction, KL,
  number of distinct completions, and the share of zero-variance groups.

## 4. Evidence that it works (measured)

`test_grpo_learns_a_verifiable_arithmetic_task` runs GRPO end to end on the
real PROMETHEUS architecture (a 2-layer MoE with 4 experts, vocabulary 16):

- The task: emit `(a + b) mod 16` as the first token. The reward is 1 if the
  digit is correct and 0 otherwise, i.e. a deterministic verifier.
- Settings: G = 24, 1 new token, temperature 1.2, lr 3e-3, 40 steps, 4 prompts.
- **Result on the dev host:** mean reward rose from 0.03 at step 1 to 0.99 at
  step 40. Over 8-step windows, the first window averaged 0.18 and the last
  0.96.
- The test asserts a gain of more than 0.3 and a final window above 0.6, to
  leave room for numerical drift across platforms.

The Rust integration test (`agent_rust/tests/agent_loop.rs`) runs a scripted
multi-turn episode:

1. It reads a failing temporary crate, patches the bug and runs
   `cargo test` inside the sandbox.
2. The agent's verifier gives the final state reward 1.0. Before the patch the
   same verifier scores the crate below 1.

This is the same reward signal the Python verifiers compute, so RL rollouts
can drive the agent loop directly.

Not done: no RLVR run on the 60B model, no coding-benchmark evaluation, no
pass@k numbers. None are claimed anywhere in this repository.

## 5. Scaling the recipe

The steps to take this to the 60B model:

1. Generate rollouts with the inference path. Use the PyTorch `generate`
   with the paged KV cache, or the C++ runtime for CPU/GPU-offloaded sampling.
   Per-rank KV memory for rollouts can be estimated with
   `estimate_rank_memory(..., rollout_kv=True)`.
2. Run the verifiers in a process pool. They are stateless and sandboxed, so
   they scale horizontally. The `skipped` field reveals misconfigured workers.
3. Run the policy update with the same FSDP2 × EP layout as pre-training. The
   frozen reference model is a second, gradient-free sharded copy (bf16).
4. Use curriculum and filtering. Drop prompts whose groups have zero variance
   for several epochs, because they carry no learning signal under GRPO.
