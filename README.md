<p align="center">
  <img src="docs/assets/logo.svg" width="96" height="96" alt="PROMETHEUS-60B logo">
</p>

<h1 align="center">PROMETHEUS-60B</h1>

<p align="center">
  <b>Sparse Mixture-of-Experts Agentic Coding &amp; Reasoning Engine</b><br>
  60.47B total / 3.51B active parameters · 262,144-token context · full-stack (model, training, runtime, agent)
</p>

<p align="center">
  <a href="https://github.com/kazah-png/prometheus-60b/actions/workflows/ci-python.yml"><img src="https://github.com/kazah-png/prometheus-60b/actions/workflows/ci-python.yml/badge.svg" alt="ci-python"></a>
  <a href="https://github.com/kazah-png/prometheus-60b/actions/workflows/ci-cpp.yml"><img src="https://github.com/kazah-png/prometheus-60b/actions/workflows/ci-cpp.yml/badge.svg" alt="ci-cpp"></a>
  <a href="https://github.com/kazah-png/prometheus-60b/actions/workflows/ci-rust.yml"><img src="https://github.com/kazah-png/prometheus-60b/actions/workflows/ci-rust.yml/badge.svg" alt="ci-rust"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="license"></a>
</p>

| layer | language | what it does |
|---|---|---|
| `prometheus/model` | PyTorch | the 60B sparse-MoE architecture (GQA, YaRN, aux-loss-free routing), with exact parameter accounting |
| `prometheus/training` | PyTorch | FSDP2 × context-parallel × expert-parallel pre-training loop, Muon/AdamW, GRPO with verifiable rewards |
| `prometheus/quantization` | Python | GGUF v3 writer/reader, Q8_0/Q4_0 codecs, AWQ calibration |
| `runtime_cpp` | C++20 (+ NVRTC CUDA) | mmap GGUF runtime, SIMD kernels, quantized KV cache, VRAM expert LRU cache |
| `agent_rust` | Rust | streaming tool-call parser, sandboxed tools, repository map, loop guard, verifiers |

> **Status: honest summary.** The architecture, training, RL, quantization,
> runtime and agent code all run and are tested at small scale (0.82M- and
> 139.5M-parameter configurations, 2–4-process CPU clusters, an RTX 4060).
> **No 60B weights have been trained**, so this repository contains no
> benchmark scores, no 60B loss curves and no 60B throughput measurements.
> Every number below is either *measured* (with host and command) or *derived*
> (arithmetic on exact counts and measured bandwidths), and is labelled as such.

## Visual tour

<p align="center">
  <img src="docs/assets/figures/terminal_demo.svg" alt="Real CLI output: exact 60B parameter check in Python, the Rust agent splitting a model turn into reasoning, text and a tool call, and the C++ runtime decoding with the VRAM expert cache" width="860">
</p>

The terminal above is real output from the three components, captured by
`scripts/make_terminal_demo.py`. Every chart in this README is drawn by
`scripts/make_figures.py` from runs and benchmarks in this repository; see
[§6.1](#61-measured-results-in-charts) or run `make figures`.

<table>
  <tr>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/training_dark.svg"><img src="docs/assets/figures/training_light.svg" alt="Pre-training loss curves: single process and 2-4 process FSDP2 x EP runs" width="100%"></picture></td>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/expert_cache_dark.svg"><img src="docs/assets/figures/expert_cache_light.svg" alt="Expert cache: second-touch admission cuts PCIe uploads at 8 MiB" width="100%"></picture></td>
  </tr>
  <tr>
    <td><b>Training actually learns:</b> tiny MoE, then FSDP2 × EP across 2–4 processes</td>
    <td><b>Runtime expert cache:</b> second-touch admission cuts PCIe traffic by 55 %</td>
  </tr>
</table>

---

## Contents

- [Visual tour](#visual-tour)
1. [Architecture](#1-architecture)
2. [Parameter breakdown](#2-parameter-breakdown)
3. [Hybrid VRAM/RAM inference pipeline](#3-hybrid-vramram-inference-pipeline)
4. [Hardware sizing guide](#4-hardware-sizing-guide)
5. [Build, test and run](#5-build-test-and-run)
6. [What has been verified](#6-what-has-been-verified)
7. [Limitations and roadmap](#7-limitations-and-roadmap)
8. [Documentation, citation and licence](#8-documentation-citation-and-licence)

---

## 1. Architecture

| | |
|---|---|
| layers | 48 (2 dense + 46 MoE), hidden 4,096, RMSNorm pre-norm |
| attention | GQA 32 query / 8 KV heads, head_dim 128 |
| position | RoPE θ = 1e6 + YaRN (factor 8 over 32,768) → 262,144 tokens |
| MoE | **312 routed experts × SwiGLU 320**, top-4, sigmoid router, route scale 2.5, + 2 shared experts |
| balancing | auxiliary-loss-free bias (no gradient) + sequence-level router z-loss |
| dense FFN | SwiGLU 14,336 in layers 0–1 |
| vocab | 151,936; ChatML + reasoning / `tool_call` / `tool_response` control tokens; untied LM head |

> **Deviation from the original brief, stated up front.** The brief asked for
> 64 experts × width 2,048. Those dimensions give **80.03B total / 9.32B
> active**, not 60B / 3.5B. PROMETHEUS-60B therefore keeps every other
> dimension and uses **fine-grained experts (312 × 320)**, which yields
> **60.47B / 3.51B**.
>
> Total parameters scale with *E·m* and active parameters with *k·m*, so
> expert granularity is the only lever that moves the two independently. The
> literal spec is kept as `SPEC_LITERAL`, and a test pins its 80,026,147,712
> count. See [docs/ARCHITECTURE.md §2](docs/ARCHITECTURE.md).

### MoE routing (one of 46 MoE layers)

```mermaid
flowchart LR
    x["h ∈ ℝ⁴⁰⁹⁶"] --> N[RMSNorm]
    N --> G["router W_g (312 × 4096), fp32"]
    G --> S["s = sigmoid(logits)"]
    S --> B["select top-4 on s + b<br/>(b: balance bias, no grad)"]
    B --> W["gate = s_top4 / Σ s_top4 × 2.5<br/>(unshifted scores)"]
    N --> D{"dispatch<br/>(bucketed · Triton grouped GEMM · EP all-to-all)"}
    W --> D
    D --> E1[expert i₁] & E2[expert i₂] & E3[expert i₃] & E4[expert i₄]
    N --> SH["2 shared experts (always on)"]
    E1 & E2 & E3 & E4 & SH --> SUM((Σ)) --> R["+ residual"]
    B -. "token counts → EMA → b ← b − γ(E·load − 1)" .-> B
```

### Training system (FSDP2 × context parallelism × expert parallelism)

```text
         mesh [dp_shard, cp, ep]        e.g. 8 × 1 × 8 = 64 ranks at 8k,
                                             2 × 4 × 8 = 64 ranks at 32k
 ┌──────────────────────────────────────────────────────────────────┐
 │ rank (d,c,e): attention · router · shared · norms → FSDP2 / world│
 │               experts e·39 … e·39+38      → FSDP2 / dp_shard·cp  │
 │               embed_tokens, lm_head       → own FSDP2 units      │
 │                                                                  │
 │  sequence: 2·cp chunks, rank c keeps chunks c and 2cp−1−c        │
 │  attention: local Q · all-gather(cp) of K,V · document mask      │
 │  tokens ──all-to-all(ep)──▶ owner rank ──experts──▶ all-to-all   │
 │  grads: reduce-scatter (fp32) · experts ×1/ep · EP-aware clip    │
 │  Muon: full-matrix Newton–Schulz for 2-D shards, local for       │
 │        expert stacks · AdamW for embeddings/norms/router         │
 └──────────────────────────────────────────────────────────────────┘
```

## 2. Parameter breakdown

Output of `python scripts/verify_60b_math.py`. The analytic formula, a meta-device
instantiation of the full model, and an independent recount must agree exactly.

| component | parameters | share | active / token |
|---|---:|---:|---:|
| embedding | 622,329,856 | 1.03 % | — |
| LM head (untied) | 622,329,856 | 1.03 % | (622,329,856) |
| attention q/k/v/o | 2,013,265,920 | 3.33 % | 2,013,265,920 |
| dense FFN (layers 0–1) | 352,321,536 | 0.58 % | 352,321,536 |
| routed experts (46 × 312) | 56,434,360,320 | 93.33 % | 723,517,440 |
| shared experts (46 × 2) | 361,758,720 | 0.60 % | 361,758,720 |
| router (+ balance bias) | 58,800,144 | 0.10 % | 58,800,144 |
| RMSNorm | 397,312 | 0.00 % | 397,312 |
| **total** | **60,465,563,664** | 100 % | **3,510,061,072** (non-embedding) |

The active count is 4,132,390,928 if the LM head is included.

Weight memory: fp32 225.3 GiB · bf16 112.6 GiB · Q8_0 59.8 GiB · Q4_0 31.7 GiB.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/parameters_dark.svg">
  <img src="docs/assets/figures/parameters_light.svg" alt="Total vs active parameters: routed experts are 93 % of the total but 21 % of the active compute">
</picture>

## 3. Hybrid VRAM/RAM inference pipeline

```mermaid
flowchart TB
    F["model.gguf<br/>mmap / CreateFileMapping, zero-copy views"] --> RS
    F --> EX
    subgraph host["host RAM (page cache)"]
        RS["resident set 4.03B params<br/>attention · norms · router · shared · embed · head"]
        EX["routed experts 56.43B params<br/>14,352 experts × 2.11 MiB (Q4_0)"]
    end
    subgraph gpu["GPU VRAM"]
        LRU["expert LRU cache<br/>(layer, expert) → gate/up/down"]
    end
    T[token] --> ATT["attention + Q8_0 KV cache<br/>(CPU today)"] --> RT["router: top-4 of 312"]
    RT -->|hit| LRU -->|"NVRTC GEMV + SwiGLU"| SUM((Σ))
    RT -->|miss| UP["upload (cuMemcpyHtoD)"] --> LRU
    RT -->|"no GPU / cache off"| CPU["AVX2·NEON Q4_0×Q8_0 GEMV<br/>persistent thread pool"] --> SUM
    EX -.-> UP
    EX -.-> CPU
    RS -.-> ATT
    SUM --> NEXT[next layer]
```

- **Today**, attention, the shared experts and the dense layers run on the CPU,
  and the GPU executes the routed experts held in the VRAM cache.
- The residency planner (`prometheus-run inspect --vram-mb N`) already computes
  the VRAM split for the target design, which also puts the resident set and
  the KV cache in VRAM. Wiring that into the engine is the top item on the
  roadmap.
- Details: [docs/MEMORY_OFFLOADING.md](docs/MEMORY_OFFLOADING.md).

## 4. Hardware sizing guide

### 4.1 Training (derived from `estimate_rank_memory`, layout as executed)

The setting is seq 8,192 and micro-batch 1, with fp32 master weights, gradients
and optimizer state, bf16 gathers, selective checkpointing, and fused chunked
cross-entropy (`loss_chunk_size: 2048`). Figures are GiB per GPU.

| cluster | mesh dp × ep | GiB / GPU | verdict |
|---|---|---:|---|
| 8 × H100 80 GB (1 node) | 1 × 8 | 113.7 | **does not fit**: full-parameter pre-training or GRPO of the 60B needs more GPUs (or optimizer offload, not implemented) |
| 16 × H100 80 GB | 2 × 8 | 71.2 | fits, ~9 GiB of headroom |
| 32 × H100 80 GB | 4 × 8 | 49.9 | fits |
| 64 × H100 80 GB (default `training_fsdp_ep.yaml`) | 8 × 8 | 39.3 | fits; 39 experts per EP rank |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/memory_per_gpu_dark.svg">
  <img src="docs/assets/figures/memory_per_gpu_light.svg" alt="Derived per-GPU memory for 60B pre-training at 8, 16, 32 and 64 GPUs against the 80 GB H100 limit">
</picture>

Without chunked cross-entropy, each row would need another 7 GiB of logits.

**Long context needs context parallelism (`cp`, implemented in v0.3.0).**
At 32k tokens, activations alone reach 96 GiB per GPU without it. Splitting
each sequence over `cp` ranks divides activations by `cp`. The cost is that
every layer keeps the all-gathered K/V of the full sequence.

| context | mesh dp × cp × ep | GiB / GPU (derived) | verdict |
|---|---|---:|---|
| 32k | 8 × 1 × 8 (64 GPUs) | 111.3 | does not fit |
| 32k | 4 × 2 × 8 (64 GPUs) | 69.3 | fits |
| 32k | 2 × 4 × 8 (64 GPUs) | 45.3 | fits |
| 262k | 1 × 16 × 8 (128 GPUs) | 106.0 | does not fit: gathered K/V = 48 GiB |
| 262k | 1 × 32 × 8 (256 GPUs) | 79.3 | at the limit, no headroom |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/context_parallel_memory_dark.svg">
  <img src="docs/assets/figures/context_parallel_memory_light.svg" alt="Derived per-GPU memory at 32k and 262k context for several context-parallel degrees against the 80 GB H100 limit">
</picture>

The 262k stage therefore also needs the gathered K/V to be recomputed or
streamed (ring attention); see the roadmap. The development configurations
train on a desktop CPU: tiny (0.82M) in seconds and debug (139.5M) at about
100–120 tokens/s (measured, i5-12400F).

### 4.2 Local inference of the 60B model (derived)

The table assumes Q4_0 weights (31.7 GiB total), a Q8_0 KV cache at 32k
context (3.19 GiB) and routed experts in host RAM.

| machine | fits? | expert cache in VRAM | notes |
|---|---|---|---|
| RTX 4060 8 GB + 32 GB DDR5 | technically, with paging | ~1.6 GiB ≈ 5 % of experts | the 29.6 GiB expert tier does not stay in RAM next to the OS, so expect SSD paging; ceiling ≈ 7–17 tok/s when experts come from NVMe |
| RTX 4060 8 GB + 64 GB DDR5 | yes | ~1.6 GiB ≈ 5 % | experts stay in page cache; target-design ceiling ≈ 36 tok/s at 4k, ≈ 24 tok/s at 32k |
| RTX 4090 24 GB + 64 GB DDR5 | yes | ~17.6 GiB ≈ 60 % | the hit rate decides throughput; measure it with `bench --cuda-experts` |
| 1 × H100 80 GB | yes, fully resident | all experts (29.6 GiB) | no host streaming |
| 262k context | add 25.5 GiB of Q8_0 KV | — | on ≤ 24 GB cards the KV cache must live in host RAM |

The tok/s figures are **upper bounds**. They are derived from bandwidths
measured on the dev host: CPU Q4_0 GEMV 23 GB/s, RTX 4060 Q4_0 GEMV 228 GB/s,
PCIe 12.8 GB/s. They are not measurements of the 60B model, which has never
been run. The derivation is in
[docs/MEMORY_OFFLOADING.md §4](docs/MEMORY_OFFLOADING.md).

## 5. Build, test and run

### 5.1 Requirements

These are the versions used during development. Newer versions should work.

| tool | dev host | needed for |
|---|---|---|
| Python | 3.11 | everything in `prometheus/` |
| PyTorch | 2.15 (CPU wheel) | model, training, RL. FSDP2/EP tests use the gloo backend, so no GPU is needed |
| CMake ≥ 3.20 + a C++20 compiler | MSVC 19.44; GCC/Clang in CI | `runtime_cpp` |
| Rust | 1.98 (MSVC) | `agent_rust` |
| NVIDIA driver + NVRTC | driver 610.88, NVRTC 12.9 | optional GPU expert cache; **no CUDA toolkit or nvcc needed** |

### 5.2 Linux / macOS

```bash
git clone https://github.com/kazah-png/prometheus-60b.git && cd prometheus-60b
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyyaml pytest

make verify          # 60B / 3.5B parameter math
make build-cpp       # cmake -S . -B build && cmake --build build
make test            # verify + CTest + pytest + cargo fmt/clippy/test
```

### 5.3 Windows (PowerShell, MSVC)

```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyyaml pytest cmake ninja
# from an "x64 Native Tools" prompt (or after vcvars64.bat):
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release; cmake --build build
ctest --test-dir build --output-on-failure
python scripts\verify_60b_math.py; python -m pytest tests
cd agent_rust; cargo test
```

GPU tests run automatically when an NVIDIA driver is present. If NVRTC is not on
the loader path, point to it with `PROMETHEUS_NVRTC`. A pip-installed copy
works: `pip install nvidia-cuda-nvrtc-cu12`, then use
`.../site-packages/nvidia/cuda_nvrtc/bin/nvrtc64_120_0.dll`.

### 5.4 Running things

```bash
# parameter audit (any config)
python -m prometheus.eval.parameter_audit --config configs/prometheus_60b_a3_5b.yaml

# pre-training: single process (CPU or 1 GPU)
python -m prometheus.training.pretrain --model-config tiny --steps 60 --seq-len 128 --out-dir runs/tiny
python -m prometheus.training.pretrain --model-config configs/prometheus_debug_150m.yaml \
       --train-config configs/training_fsdp_ep.yaml --steps 100 --seq-len 512 --out-dir runs/debug
# pre-training: FSDP2 x expert parallel (dp_shard * ep must equal the number of processes)
torchrun --nproc-per-node 8 -m prometheus.training.pretrain --model-config configs/prometheus_debug_150m.yaml \
       --dp-shard 2 --ep 4 --dtype bfloat16 --activation-checkpointing selective --checkpoint-layers 2 6 10
# + context parallelism (dp_shard * cp * ep processes; seq_len divisible by 2 * cp)
torchrun --nproc-per-node 8 -m prometheus.training.pretrain --model-config configs/prometheus_debug_150m.yaml \
       --dp-shard 1 --cp 4 --ep 2 --seq-len 4096 --loss-chunk-size 1024

# export to GGUF and run the C++ runtime
python scripts/export_gguf.py --preset debug --type q4_0 --out build/debug_q4_0.gguf
build/prometheus-run inspect  build/debug_q4_0.gguf --vram-mb 8192 --ctx 32768
build/prometheus-run generate build/debug_q4_0.gguf --tokens 1,2,3 --n 32
build/prometheus-run bench    build/debug_q4_0.gguf --n 128 --cuda-experts --expert-cache-mb 64
build/prometheus-run bench    build/debug_q4_0.gguf --n 128 --cuda-experts --expert-cache-mb 8 --admit second
build/prometheus-run selftest

# agent: parse a token stream, map a repo, run a tool, verify, or drive an episode
cd agent_rust
cargo run -- repo-map .. --budget 800
cargo run -- tool .. '{"name":"search_code","arguments":{"pattern":"fn dispatch"}}'
cargo run -- verify ../agent_rust
cargo run -- run --root /path/to/repo --task "fix the failing test" --model-cmd "<your model server cmd>" --max-turns 20
```

When a run names a cluster YAML on a single process, the loop keeps the YAML's
optimizer and checkpoint policy and collapses the mesh to 1 × 1.

GRPO from Python:

```python
from prometheus.model.transformer import PrometheusForCausalLM
from prometheus.model.config import debug_config
from prometheus.training.rlvr_grpo import GRPOConfig, GRPOTrainer, ModelPolicy
from prometheus.training.verifiers import VerifierSuite

model = PrometheusForCausalLM(debug_config())
policy = ModelPolicy(model, decode=my_tokenizer_decode)
trainer = GRPOTrainer(policy, VerifierSuite(), GRPOConfig(group_size=8, kl_coeff=0.04))
history = trainer.train(prompts, steps=100)   # prompts: [(prompt_ids, prompt_text), ...]
```

## 6. What has been verified

These are the numbers from the final run on the dev host (Windows 11, i5-12400F,
RTX 4060 8 GB, 32 GB RAM).

| suite | result |
|---|---|
| `scripts/verify_60b_math.py` | PASS: 60,465,563,664 total / 3,510,061,072 active; three counts agree |
| `pytest tests` (205 tests, including CUDA and multi-process) | 205 passed |
| C++ unit tests (`prometheus-tests`) | 206 checks, 0 failures (GPU tests included) |
| CTest | 3 / 3 |
| `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test` | clean; 27 unit + 4 integration tests |
| GitHub Actions (Ubuntu + Windows runners) | all green. `ci-cpp`: GCC, Clang and MSVC builds with CTest, plus an aarch64 (NEON) cross-compile. `ci-python`: 204 passed and 1 skipped (the CUDA test; runners have no GPU) on both OSes. `ci-rust`: fmt, clippy and 27 + 4 tests on both OSes |

Selected measurements. Each one is reproducible with the referenced test or
command.

| what | result |
|---|---|
| FSDP2 × EP vs single process, 2–4 gloo ranks | gradients equal to ≤ 5.5e-7 (relative); parameters after one Muon+AdamW step equal to ≤ 4.8e-5 |
| context parallelism vs single process (dp × cp × ep = 1×2×1, 2×2×1, 1×2×2, 1×4×1; packed rows with padding) | loss equal to ≤ 9.5e-7, gradients to ≤ 9.8e-7 (relative); post-step parameters to ≤ 4.1e-5 |
| distributed loop (EP=2 / bf16 FSDP2 / 2×2 + selective checkpointing) | all ranks agree; loss 6.25 → 3.1–3.7 in 12 steps |
| loop with cp = 2 vs single process | identical per-step loss to 5 decimals (6 steps); cp 2 × ep 2 with recomputation: 6.25 → 3.70 in 12 steps |
| tiny model pre-training (60 steps, CPU) | loss 6.26 → 0.47 on a learnable synthetic corpus |
| aux-loss-free balancing (tiny, 150 steps) | load deviation 0.112 (off) → 0.051 (γ = 1e-3) → 0.029 (γ = 1e-2), same final loss |
| GRPO toy verifiable task | mean reward 0.03 → 0.99 in 40 steps |
| C++ vs PyTorch logits, exact mode | max \|Δ\| ≈ 1e-7 (F32, Q8_0, Q4_0) |
| GPU Q4_0 GEMV, RTX 4060 | 209–235 GB/s across sessions, ≈ 77–86 % of the 272 GB/s spec (first kernel version: 31.6 GB/s) |
| CPU Q4_0 GEMV, i5-12400F | 12–23 GB/s depending on background load (best runs 22.6–23.4) |
| debug model decode (139.5M, Q4_0, 128 steps) | CPU 113–209 tok/s (range spans background load); GPU experts with a 64 MiB LRU: 182–191 tok/s at a 95 % hit rate |
| expert-cache admission, 8 MiB VRAM cache (debug model, 128 steps) | `--admit second` vs `always`: PCIe uploads 400.1 → 180.6 MiB, evictions 1,653 → 728, hit rate 34.1 % → 39.1 % (deterministic counters) |
| fused chunked cross-entropy (debug model, 4 × 4,096 tokens, CPU) | peak memory 24.8 → 17.5 GB, same loss to 1e-6 |
| agent episode | patches a failing crate, `cargo test` passes inside the sandbox, verifier reward 1.0 |

### 6.1 Measured results in charts

Regenerate with `make figures`. That runs `scripts/make_figures.py --collect`,
which takes about 2 minutes on a 6-core CPU, and
`scripts/collect_runtime_measurements.py`, which needs the built runtime and a
GPU for the CUDA rows. Raw data lives in
[`docs/assets/data/`](docs/assets/data).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/router_balance_dark.svg">
  <img src="docs/assets/figures/router_balance_light.svg" alt="Router load deviation over 150 steps for gamma 0, 1e-3 and 1e-2">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/grpo_dark.svg">
  <img src="docs/assets/figures/grpo_light.svg" alt="GRPO mean verifier reward rising from 0.03 to 0.99 in 40 steps">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/figures/runtime_bandwidth_dark.svg">
  <img src="docs/assets/figures/runtime_bandwidth_light.svg" alt="Measured CPU and GPU Q4_0 GEMV bandwidth and host-to-device copy bandwidth">
</picture>

## 7. Limitations and roadmap

Not done, and not claimed:

- The 60B model has not been trained. There are no benchmarks and no 60B
  throughput or memory measurements.
- FSDP2/EP is verified on CPU (gloo, ≤ 4 processes). It has not been run with
  NCCL on GPUs or across nodes.
- Pipeline and tensor parallelism are planned but not executed. Context
  parallelism is executed and tested (v0.3.0). It uses the all-gather design,
  so the gathered K/V (48 GiB per GPU at 262k) does not shrink with `cp`.
- Packed-row document masks are materialised as dense `[T/cp, T]` tensors.
  At long context a production run would build them inside the attention
  kernel (FlexAttention block masks), and that is not implemented.
- The Triton grouped-GEMM kernel has not been executed: there is no Triton
  wheel on the Windows dev host. Its PyTorch fallback is tested.
- The C++ runtime runs attention and the shared experts on the CPU. The GPU
  holds only the routed-expert cache.
- The aarch64/NEON kernels are cross-compiled in CI but not executed. CI
  runners have no GPU, so the CUDA path is tested only on the dev host's
  RTX 4060.

Next steps, in priority order:

1. GPU-resident attention, shared experts and KV cache in the runtime
   (the planner already sizes them).
2. For the 262k stage: recompute the gathered K/V in backward (or ring
   attention) and kernel-side document masks.
3. Optimizer-state CPU offload so a single 8-GPU node can fine-tune.
4. NCCL validation on a multi-GPU node, recording measured tokens/s and memory
   alongside the derived estimates.

Done in v0.3.0: context parallelism (`cp`, load-balanced K/V all-gather),
with gradients equal to the single-process ones and the 32k stage fitting in
64 × 80 GB (derived). Done in v0.2.0: second-touch admission for the expert
cache (`--admit second`) and the fused chunked cross-entropy
(`loss_chunk_size`).

## 8. Documentation, citation and licence

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): model, parameter derivation,
  routing, distributed layout and its verification.
- [docs/MEMORY_OFFLOADING.md](docs/MEMORY_OFFLOADING.md): tiers, quantization,
  measured bandwidths, 60B sizing.
- [docs/RLVR_METHODOLOGY.md](docs/RLVR_METHODOLOGY.md): verifiers, GRPO
  objective, evidence.
- [docs/INFORME_INGENIERIA.md](docs/INFORME_INGENIERIA.md): engineering
  report for v0.1.0 to v0.3.0 (Spanish). It covers decisions, bugs found, measurements
  and limitations.
- [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) ·
  [CITATION.cff](CITATION.cff)

Maintained by [@kazah-png](https://github.com/kazah-png). Licensed under the [Apache License 2.0](LICENSE).
