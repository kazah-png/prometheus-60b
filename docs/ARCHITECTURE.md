# PROMETHEUS-60B architecture

This document describes the model and the training system as implemented. Every
number below is produced by code in this repository:
`scripts/verify_60b_math.py`, `prometheus.eval.parameter_audit` and
`prometheus.training.distributed.estimate_rank_memory`. Each one is pinned by a
test.

## 1. Model at a glance

| hyper-parameter | value | notes |
|---|---|---|
| vocabulary | 151,936 | Qwen-compatible size; includes 8 agentic control tokens |
| hidden size | 4,096 | |
| layers | 48 | 2 dense, then 46 MoE |
| attention | 32 query heads / 8 KV heads, head_dim 128 | GQA 4:1, no bias |
| dense FFN (layers 0–1) | SwiGLU 14,336 | for routing stability early in the network |
| routed experts | **312 per MoE layer, SwiGLU width 320** | see §2 for why it isn't 64 × 2,048 |
| shared experts | 2 per MoE layer, width 320 each (fused 640) | always active |
| routing | top-4 of 312, sigmoid scores, route scale 2.5 | aux-loss-free bias balancing |
| position encoding | RoPE θ = 1e6, YaRN factor 8 over 32,768 | 262,144 max positions |
| norm | RMSNorm, ε = 1e-5, pre-norm | |
| LM head | untied | |

```mermaid
flowchart TD
    T[token ids] --> E[embed_tokens 151,936 x 4,096]
    E --> L0[2 x dense block\nGQA attention + SwiGLU 14,336]
    L0 --> M[46 x MoE block]
    M --> N[final RMSNorm] --> H[lm_head 4,096 -> 151,936]
    subgraph MoE block
        direction TB
        A[RMSNorm -> GQA attention 32q/8kv + YaRN RoPE] --> R[RMSNorm -> router W_g: 312 x 4,096]
        R -->|sigmoid scores + balance bias -> top-4| D{dispatch}
        D --> X1[expert e1 SwiGLU 320]
        D --> X2[expert e2]
        D --> X3[expert e3]
        D --> X4[expert e4]
        R --> S[2 shared experts SwiGLU 2 x 320]
        X1 & X2 & X3 & X4 -->|gate x 2.5| C((sum))
        S --> C
    end
```

## 2. Exact parameter accounting

### 2.1 Shipped configuration (`configs/prometheus_60b_a3_5b.yaml`)

| component | formula | parameters | active per token |
|---|---|---:|---:|
| embedding | 151,936 × 4,096 | 622,329,856 | (lookup, excluded) |
| LM head (untied) | 4,096 × 151,936 | 622,329,856 | (reported separately) |
| attention q/k/v/o | 48 × (2·4096² + 2·4096·1024) | 2,013,265,920 | 2,013,265,920 |
| dense FFN | 2 × 3·4096·14,336 | 352,321,536 | 352,321,536 |
| routed experts | 46 × 312 × 3·4096·320 | 56,434,360,320 | 46 × **4** × 3·4096·320 = 723,517,440 |
| shared experts | 46 × 2 × 3·4096·320 | 361,758,720 | 361,758,720 |
| router (+ balance bias) | 46 × (312·4096 + 312) | 58,800,144 | 58,800,144 |
| RMSNorm | 48 × 2 × 4096 + 4096 | 397,312 | 397,312 |
| **total** | | **60,465,563,664** | **3,510,061,072** |

"Active" follows the usual convention and excludes the embedding lookup and the
LM head. If the LM head is included, it is 4,132,390,928. Three independent
counts must agree exactly, and `tests/test_parameter_count.py` enforces it:

1. the analytic formula (`PrometheusConfig.parameter_breakdown`);
2. instantiating the full 60B module tree on the `meta` device and summing
   `numel()`;
3. a separate re-derivation (`parameter_audit.independent_module_count`).

### 2.2 Why not 64 experts × 2,048?

The brief lists 64 routed experts of width 2,048 together with the 60B / 3.5B
targets. Those dimensions are arithmetically inconsistent with the targets:

| | routed / layer | total | active |
|---|---:|---:|---:|
| brief, literal (64 × 2,048, top-4, 2 shared × 2,048) | 1,610,612,736 | **80,026,147,712** | **9,323,813,760** |
| shipped (312 × 320, top-4, 2 shared × 320) | 1,226,833,920 | **60,465,563,664** | **3,510,061,072** |

`SPEC_LITERAL` in `prometheus/model/config.py` keeps the literal numbers, and a
test pins 80,026,147,712, so the discrepancy cannot be hidden.

The fix keeps every other hyper-parameter and changes only the **expert
granularity**, because it is the one lever that moves total and active counts
independently:

- total routed parameters ∝ `E · m` (number of experts × width);
- active routed parameters ∝ `k · m` (top-k × width).

With `k = 4` fixed, `m = 320` brings active down to 3.51B. Then `E = 312` brings
total up to 60.47B, and 312 = 8 × 39 also divides evenly for expert
parallelism (EP = 8). Fine-grained experts with this granularity follow the
DeepSeek-MoE / Qwen-MoE line of work.

## 3. Attention and long context

- **GQA 4:1.** K/V are 8 × 128 = 1,024 wide. A Q8_0 KV cache costs
  48 · 2 · 1,024 · 34/32 = **104,448 B per token**: 3.19 GiB at 32k tokens and
  25.5 GiB at 262,144 tokens. A pure-8-bit estimate without block scales gives
  3.0 / 24.0 GiB.
- **YaRN** (`prometheus/model/rope.py`). Frequencies are split into
  extrapolated, interpolated and blended bands by `beta_fast = 32` and
  `beta_slow = 1` over the original 32,768-token window, with scale factor 8.
  The attention temperature is `0.1·ln(8) + 1`.
  - `tests/test_yarn_rope.py` checks that high-frequency bands are untouched,
    low-frequency bands are divided by 8, the ramp is monotone, and the table
    matches the closed-form reference.
- **KV caches.** A static cache and a paged cache (fixed-size blocks plus a
  block table) live in PyTorch. A quantized Q8_0 cache lives in the C++
  runtime.
- `prometheus/eval/needle_in_haystack.py` builds needle-retrieval grids. No
  262k-token evaluation of a trained model has been run, because no 60B
  weights exist.

## 4. Mixture-of-experts layer (`prometheus/model/moe.py`)

### 4.1 Router

```
logits = x · W_gᵀ                    (fp32)
s      = sigmoid(logits)
top-k selection on  s + b            (b = balance bias, no gradient)
gate_i = s_i / Σ_topk s_j · 2.5      (gate values from the *unshifted* scores)
```

- **Auxiliary-loss-free balancing.** `b` is an `nn.Parameter` with
  `requires_grad=False`. The audit counts it, but it never enters an optimizer.
  Every `bias_update_interval` steps:
  `load_ema ← β·load_ema + (1−β)·load` and `b ← clamp(b − γ·(E·load_ema − 1), −1, 1)`.
  - The error is *relative* to the uniform target. As a result γ has the same
    per-step scale as the DeepSeek-V3 sign rule (`b ← b − γ·sign(err)`), which
    is also available as `router_bias_rule: sign`.
  - In the tiny pre-training run (150 steps, E = 8), the EMA load deviation at
    step 150 was 0.112 with γ = 0, 0.051 with γ = 1e-3 and 0.029 with
    γ = 1e-2. The final loss was the same in all three runs (measured, CPU).
  - Under data parallelism, `synchronized_balance_update` all-reduces the
    per-expert counts first, so every rank applies the identical bias.
- **z-loss.** `1e-4 · mean(logsumexp(logits)²)` is applied per sequence. It
  keeps router logits small enough for bf16.

### 4.2 Dispatch

| path | where | used for |
|---|---|---|
| bucketed (sort by expert, per-expert GEMMs, `index_add_`) | `StackedExperts._forward_bucketed` | default, dropless |
| dense reference (all experts, then gather) | `_forward_dense` | test oracle only |
| Triton grouped GEMM (tile map over sorted tokens) | `prometheus/kernels/triton_moe_dispatch.py` | CUDA + Triton; torch fallback elsewhere |
| expert-parallel all-to-all | `expert_parallel_forward` | `ep > 1` |

Expert weights are stored as two stacked tensors, `gate_up_proj [2E, m, H]` and
`down_proj [E, H, m]`. One expert's three matrices are contiguous slices, which
lets the GGUF exporter, EP sharding and Muon's batched Newton–Schulz work
directly on them.

## 5. Agentic tokens and chat format

ChatML (`<|im_start|>role … <|im_end|>`) plus six structural tags:

- the reasoning block `<think>` … `</think>`;
- `<tool_call>{"name": …, "arguments": {…}}</tool_call>`;
- `<tool_response>` … `</tool_response>`.

They are exported to GGUF as `tokenizer.ggml.special_tokens`. The Python
verifiers and the Rust stream parser build the opening reasoning tag from parts
(see CONTRIBUTING.md).

## 6. Distributed training (`prometheus/training/`)

### 6.1 Layout executed by `parallelize_model`

The device mesh is `[dp_shard, cp, ep]` (`WORLD_SIZE = dp_shard · cp · ep`),
using the torchtitan layout. With `cp = 1` it reduces to `[dp_shard, ep]`;
context parallelism is described in §6.2.

```mermaid
flowchart LR
    subgraph rank["rank (d, e)"]
        direction TB
        P1["attention, router, shared experts, norms<br/>FSDP2 over all ranks"]
        P2["routed experts e·E/ep … (e+1)·E/ep − 1<br/>FSDP2 over dp_shard"]
        P3["embed_tokens / lm_head<br/>separate FSDP2 units"]
    end
    rank -- "all-to-all over ep: token rows + local expert ids" --> rank2["ep peers"]
    rank -- "reduce-scatter grads (fp32)" --> world["world / dp_shard groups"]
```

1. Tokens go to the rank that owns their expert through a differentiable
   `all_to_all_single`. The backward pass is the transposed exchange. Counts
   are exchanged first, so dispatch is dropless and has no capacity factor.
2. Expert gradients arrive **summed over the ep peers** that routed tokens to
   them. `scale_expert_gradients` divides by `ep`. With FSDP's 1/dp_shard
   averaging, the result equals the gradient of the global mean loss.
3. The global norm used for clipping adds the per-mesh DTensor norms to an
   all-reduce of the expert slices over `ep` (`ep_aware_grad_norm`).
4. **Muon** needs a whole matrix for Newton–Schulz. Sharded 2-D weights are
   gathered (`full_tensor`), orthogonalised and re-sliced locally. Expert
   stacks sharded on dim 0 keep whole experts, so they are processed shard by
   shard with no communication.
5. `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` applies when
   `dtype: bfloat16`. The LM head outputs fp32 so the cross-entropy runs in
   fp32.
6. Selective activation checkpointing recomputes `checkpoint_layers`
   (`enable_activation_checkpointing`). Recomputation re-executes the EP
   all-to-all, and this is tested.

**Verification** (`tests/test_distributed_multiproc.py`, real gloo process
groups on CPU, tiny MoE). Each distributed run is compared against one process
that optimises the same objective:

| mesh | loss | grads (max rel.) | global norm (rel.) | params after Muon+AdamW step (max rel.) |
|---|---:|---:|---:|---:|
| dp 2 × ep 1 | 0 | 0 | 1.1e-7 | 1.5e-6 |
| dp 1 × ep 2 | 0 | 5.3e-7 | 1.1e-7 | 1.6e-5 |
| dp 2 × ep 2 | 4.8e-7 | 5.5e-7 | 0 | 4.8e-5 |

The full training loop is also run at three settings: 2 ranks with pure EP;
2 ranks of bf16 FSDP2; and 2 × 2 with selective checkpointing. In each case
every rank reports the same loss and router statistics, and the loss drops
from about 6.25 to 3.1–3.7 in 12 steps.

Not verified: NCCL on GPUs, multi-node runs, and anything at 60B scale.
Pipeline (`pp`) and tensor (`tp`) parallelism are validated by `ParallelPlan`
but not executed by the loop. `parallelize_model` refuses `pp > 1` or `tp > 1`
with an explicit error.

### 6.2 Context parallelism (`prometheus/training/context_parallel.py`)

Context parallelism (CP) splits one sequence over `cp` ranks. The design is
the all-gather CP described in *The Llama 3 Herd of Models* (§3.3), not ring
attention.

1. **Load-balanced split.** The sequence is cut into `2·cp` chunks and rank
   `c` keeps chunks `c` and `2cp−1−c`. Under a causal mask, late chunks cost
   more than early ones; pairing each chunk with its mirror gives every rank
   exactly the same number of (query, key) pairs (`cp_causal_work`, tested).
   A contiguous split would give the last rank about `2cp−1` times the work
   of the first.
2. **Attention.** Each rank computes Q, K and V for its own tokens and applies
   RoPE with their *global* positions. `GroupedQueryAttention` then
   all-gathers K and V over the `cp` group (`gather_sequence`). Its backward
   is an all-reduce of the gathered gradient, keeping the rank's own chunk.
   With 4:1 GQA, the gathered K and V are each a quarter of the hidden size.
3. **Mask.** Keys arrive rank-major (rank 0's two chunks, then rank 1's, …),
   not in sequence order. Softmax attention is invariant to permuting keys
   together with the mask, so `cp_attention_bias` builds a `[B, 1, T/cp, T]`
   mask from global positions and packed-document ids. It keeps keys that are
   not in the future, in the same document and not padding; a padding query
   sees itself. The test checks it equals the single-process
   `block_diagonal_mask` with rows and columns permuted.
4. **Targets and loss.** A rank's tokens are not contiguous, so targets are
   shifted before sharding and the model is called with
   `labels_shifted=True`. FSDP averages gradients over the world, so each
   rank backpropagates `L_c = cp · CE_sum_c / N + z_c`, where `N` is the
   target count all-reduced over the CP group (`cp_scaled_loss`). The mean of
   `L_c` over the group is exactly the group's token-mean loss plus z-loss. A
   rank whose slice has no valid target contributes 0, not NaN.
5. **Mesh.** `parallelize_model` builds `[dp_shard, cp, ep]` for the dp and cp
   groups and `[dp_shard·cp, ep]` for the ep group and the expert FSDP
   sub-mesh. Both have the same row-major rank order. Data streams are
   indexed by `(d, e)`; the `cp` ranks of a stream share its rows.

**Verification** (`tests/test_context_parallel.py`, gloo on CPU, tiny MoE,
packed rows with several documents and padded tails):

| mesh dp × cp × ep | loss | grads (max rel.) | global norm (rel.) | params after step (max rel.) |
|---|---:|---:|---:|---:|
| 1 × 2 × 1 | 4.8e-7 | 9.8e-7 | 0 | 4.1e-5 |
| 2 × 2 × 1 | 9.5e-7 | 6.3e-7 | 2.1e-7 | 4.8e-6 |
| 1 × 2 × 2 | 9.5e-7 | 5.8e-7 | 2.1e-7 | 6.9e-6 |
| 1 × 4 × 1 | 4.8e-7 | 6.5e-7 | 0 | 3.6e-5 |

The training loop with `cp = 2` reproduces the single-process per-step loss
to five decimals. With `cp 2 × ep 2` and selective checkpointing, where
recomputation re-runs both the K/V all-gather and the token all-to-all, all
ranks agree and the loss drops from 6.25 to 3.70 in 12 steps.

Limits:

- Every layer keeps the gathered K/V of the full sequence for backward:
  `L · seq · kv_dim · 4` B, which is 48 GiB at 262k and does not shrink with
  `cp`. The 262k stage needs that K/V to be recomputed in backward, or
  streamed with ring attention. Neither is implemented.
- The mask is a dense fp32 tensor (`[T/cp, T]` per row, 1 GiB at 32k with
  `cp = 4`). Kernel-side document masks (FlexAttention) are not implemented.
- A KV cache is incompatible with CP: CP is a training-time layout, and
  generation runs unsharded.

### 6.3 Per-rank memory for the 60B model (derived, not measured)

These figures come from `estimate_rank_memory`, with seq 8,192, micro-batch 1,
fp32 master weights, gradients and optimizer state, bf16 gathers, selective
checkpointing, and the fused chunked cross-entropy (`loss_chunk_size: 2048`,
the default in `training_fsdp_ep.yaml`). Values are GiB per rank. The last
column shows the total with materialised logits (9.3 GiB instead of 2.3 GiB).

| ranks (dp × ep) | weights | grads | Muon | AdamW | gather peak | activations | logits | **total** | without chunked CE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 (1 × 8) | 28.2 | 28.2 | 27.6 | 1.2 | 2.3 | 24.0 | 2.3 | **113.7** | 120.7 |
| 16 (2 × 8) | 14.1 | 14.1 | 13.8 | 0.6 | 2.3 | 24.0 | 2.3 | **71.2** | 78.1 |
| 32 (4 × 8) | 7.0 | 7.0 | 6.9 | 0.3 | 2.3 | 24.0 | 2.3 | **49.9** | 56.9 |
| 64 (8 × 8) | 3.5 | 3.5 | 3.4 | 0.2 | 2.3 | 24.0 | 2.3 | **39.3** | 46.2 |

Consequences:

- One 8 × 80 GB node **cannot** fully pre-train the 60B model in this layout.
- 16 × 80 GB fits with ~9 GiB of headroom; 32–64 GPUs leave ample room.
- At 32k context the activation term alone grows to 96 GiB per rank (111 GiB
  total at 64 ranks). Context parallelism (§6.2) divides activations by `cp`
  and adds the gathered K/V:

| context | ranks dp × cp × ep | state | activations | gathered K/V | gather peak + logits | **total** |
|---|---|---:|---:|---:|---:|---:|
| 32k | 64 = 8 × 1 × 8 | 10.6 | 96.0 | 0 | 4.6 | **111.3** |
| 32k | 64 = 4 × 2 × 8 | 10.6 | 48.0 | 6.0 | 4.6 | **69.3** |
| 32k | 64 = 2 × 4 × 8 | 10.6 | 24.0 | 6.0 | 4.6 | **45.3** |
| 262k | 128 = 1 × 16 × 8 | 5.3 | 48.0 | 48.0 | 4.6 | **106.0** |
| 262k | 256 = 1 × 32 × 8 | 2.7 | 24.0 | 48.0 | 4.6 | **79.3** |

"State" is weights, gradients and Muon/AdamW buffers. The 32k stage fits at
64 × 80 GB with `cp = 4`. At 262k the gathered K/V dominates and does not
shrink with `cp`, so 256 GPUs end up at the 80 GB limit with no headroom.

**Fused chunked cross-entropy.** `LMHead` computes the loss `loss_chunk_size`
rows at a time and recomputes each chunk in backward, so the `[tokens, vocab]`
logits are never materialised. Loss and gradients match the materialised
version (`tests/test_pretrain.py`), including under FSDP2 × EP with selective
checkpointing (`tests/test_distributed_multiproc.py`).

- **Measured** on the debug model (vocab 32k, 4 × 4,096 tokens,
  forward + backward on CPU): peak process commit went from 24.8 GB to
  17.5 GB with `loss_chunk_size=1024`, with the same loss to 1e-6.

### 6.4 The loop (`prometheus/training/pretrain.py`)

One optimizer step does the following:

1. Draw `dp_shard × ep × micro_batch × grad_accum` packed rows from a
   deterministic permutation. Each data stream `(d, e)` takes a disjoint
   slice; with `cp > 1` its `cp` ranks split every row (§6.2).
2. Mask targets that fall on padding or cross a document boundary.
3. Forward and backward, with FSDP2 gradient sync only on the last micro-step.
4. Apply the 1/ep expert-gradient correction, then global-norm clipping.
5. Muon/AdamW update, with linear warmup followed by cosine decay to
   `min_lr_ratio`.
6. Synchronized router-bias update.
7. Write a JSONL metrics line (loss, lr, grad-norm, measured tokens/s, load
   deviation) and save per-rank checkpoints.

Resuming from a checkpoint is bit-exact (`tests/test_pretrain.py`).

## 7. Optimiser

- **Muon** (momentum 0.95, Nesterov, 5 Newton–Schulz steps with coefficients
  3.4445 / −4.7750 / 2.0315, update scale `sqrt(max(1, rows/cols))`) is used
  for every 2-D/3-D hidden matrix. The 3-D expert stacks are orthogonalised in
  a batch over the expert axis.
- **AdamW** (β = 0.9 / 0.95, wd 0.1) is used for embeddings, LM head, norms
  and router.
- `HybridMuonAdamW` owns the schedule and global-norm clipping, so a resume
  needs a single state dict.

## 8. What is and is not established

| claim | status |
|---|---|
| 60.47B total / 3.51B active | exact, three independent counts |
| forward/backward/generation of the architecture | tested at debug (139.5M) and tiny (0.82M) scale |
| FSDP2 × EP gradients equal single-process gradients | tested, 2–4 gloo processes, CPU |
| context-parallel gradients equal single-process gradients | tested, 2–4 gloo processes, CPU, packed rows |
| aux-loss-free balancing reduces load imbalance in training | measured on the tiny model |
| GRPO improves a verifiable task | measured on a toy arithmetic task (see RLVR_METHODOLOGY.md) |
| C++ runtime reproduces PyTorch logits | max \|Δ\| ≈ 1e-7 in exact mode |
| 60B trained weights, benchmark scores, cluster throughput | **do not exist** |
