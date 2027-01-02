# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Add `inspect --header-only --summary-json` for one locale-independent
  schema-1 aggregate container inventory: exact serialized sizes, counts,
  byte totals by admitted type and unassigned data-region bytes. Omit
  path, metadata text, tensor names/descriptors and payloads; report only
  after the existing full structural validation. Reject conflicting
  options without emitting a partial report. No model-specific checks,
  inference, container parsing or residency calculation changed.
- Add `inspect --header-only` for validated GGUF container diagnostics
  without model-specific parameter parsing or residency planning. Keep
  tensor row limits, byte totals and all existing container checks;
  explicitly label the omitted model-specific checks.

### Fixed
- Apply an explicit GGUF diagnostic array display limit at every nesting
  level rather than falling back to the default inside child arrays.
  Render zero-limit nonempty arrays without a leading separator and
  preserve empty arrays and all stored values. Independent serialized
  fixtures verify nested bounds and unchanged bytes.
- Preserve finite stored GGUF floating-point values in diagnostic output
  with round-trip decimal precision and the classic numeric locale.
  Render signed zero, infinities and NaNs explicitly, retain exact integer
  values, and separate even long metadata keys from their displayed value.
  Independent raw-bit and byte-level CLI fixtures do not modify any
  metadata, model or inference behavior.
- Make GGUF inspection labels byte-preserving and single-line in diagnostic
  output. Quote metadata string values, tensor names and the displayed input
  path, escape quote/backslash delimiters and encode non-printable or non-ASCII
  bytes as fixed-width hexadecimal escapes. Stored strings and identifiers
  remain unchanged; independent C++ and CLI fixtures cover all 256 byte values.
- Validate the input path and opened file before mapping GGUF bytes. Reject
  embedded NULs, non-regular objects and unrepresentable or empty sizes;
  POSIX opens nonblocking so an unopened FIFO cannot stall validation.
  Independent mapping fixtures cover both ordinary and malformed paths.
- Reject distinct GGUF tensor records with overlapping serialized payloads.
  An offset-ordered private interval check preserves the original public
  descriptor order, existing aligned gaps, and exact end-of-file views.
  Independent byte-occupancy fixtures cover all four supported encodings,
  reversed records, exact contact, nesting and partial overlap.
- Require valid UTF-8 scalar encodings in GGUF tensor names without
  normalizing identifiers or changing string-valued metadata. Independent
  fixtures cover 1,025 accepted names and 306 malformed sequence placements,
  including truncated, overlong and surrogate encodings.
- Enforce GGUF v3's metadata-key and tensor-name byte limits before copying
  identifier strings. Reject empty, malformed hierarchical ASCII metadata keys
  and empty tensor names, while preserving numeric key components and
  arbitrary existing string values. Independent fixtures exercise the exact
  length boundaries, oversized prefixes, and malformed names.
- Reject ambiguous GGUF header records: duplicate metadata keys or tensor
  names, NUL bytes in identifiers, non-binary boolean encodings, and
  alignment metadata with the wrong type. Check array element types and
  minimum serialized lengths before allocating, including empty arrays.
  Independent fixtures cover valid nested arrays and malformed records.
- Validate GGUF tensor shapes, quantized row widths and full data extents
  before exposing views into an mmap. Reject truncated padding, invalid
  dimensions and out-of-range byte counts without relying on unchecked
  size arithmetic. Regression tests use small, independently written headers
  rather than trained models.

## [0.3.0] - 2026-12-14

### Added
- **Context parallelism** (`cp`, `prometheus/training/context_parallel.py`).
  One sequence is split over `cp` ranks with the all-gather design from
  *The Llama 3 Herd of Models*:
  - Load-balanced split: `2·cp` chunks, rank `c` keeps chunks `c` and
    `2cp−1−c`, so every rank does exactly the same causal attention work.
  - `GroupedQueryAttention` all-gathers K/V over the `cp` group after RoPE
    with global positions. The backward is a differentiable all-reduce.
  - Packed-document masks are built from global positions. Targets are
    shifted before sharding (`labels_shifted=True` in the model).
    `cp_scaled_loss` makes FSDP's world-mean gradient equal the unsharded one.
  - `parallelize_model` runs a `[dp_shard, cp, ep]` mesh. Experts are
    FSDP-sharded over `dp_shard·cp`. The loop takes `--cp` (or
    `parallel.cp` in YAML).
  - Verified with gloo on CPU against a single process for
    dp × cp × ep ∈ {1×2×1, 2×2×1, 1×2×2, 1×4×1}: gradients equal to
    ≤ 9.8e-7. The `cp = 2` loop reproduces the single-process losses, and
    `cp 2 × ep 2` with selective recomputation trains with all ranks agreeing.
- `estimate_rank_memory` models CP. Activations are divided by `cp`, plus the
  gathered K/V term (`cp_kv_gib`), plus an optional dense-mask term
  (`attn_mask_gib`). Derived results: the 32k stage fits on 64 × 80 GB with
  `cp = 4` (45.3 GiB per GPU, 111.3 without CP). At 262k the gathered K/V
  (48 GiB) does not shrink with `cp`, which is documented as the next limit.
- A new chart, `context_parallel_memory`, light and dark.
- **Visual tour in the README.** It shows a terminal card with real output
  from all three components, plus seven charts with light and dark variants
  that follow the GitHub theme through `<picture>`. The charts cover:
  - the parameter split (exact);
  - per-GPU training memory (derived, labelled);
  - pre-training loss curves (single process and FSDP2 × EP), router
    balancing and the GRPO reward;
  - runtime bandwidth (min/median/max over 5 runs) and expert-cache
    admission. These two come from measurements.
- `scripts/make_figures.py` re-runs the experiments with `--collect` and
  redraws every chart from `docs/assets/data/*.json`.
- `scripts/collect_runtime_measurements.py` runs the C++ benchmarks
  repeatedly and stores min/median/max. Local paths are stripped from its
  output.
- `scripts/make_terminal_demo.py` captures real CLI output and renders it as
  SVG.
- A `make figures` target, and a `figures` optional dependency (matplotlib).
  Tests and CI do not need it.

### Changed
- Attention with an explicit additive mask now goes through
  `scaled_dot_product_attention` (memory-efficient kernels on GPU) instead of
  the eager fp32 path.
- Charts are deterministic: a fixed `svg.hashsalt` keeps unchanged data from
  producing SVG diffs.
- Checkpoints record `cp` in their layout when `cp > 1`. Older checkpoints
  (`cp = 1`) still load.
- The version is now 0.3.0 everywhere (Python, CMake, Cargo, CITATION).

## [0.2.0] - 2026-12-14

### Added
- **Fused chunked cross-entropy** (`LMHead`, `loss_chunk_size`). The loss is
  computed chunk by chunk with per-chunk recomputation, so the
  `[tokens, vocab]` logits are never materialised.
  - Loss and gradients match the materialised version, including under
    FSDP2 × EP with selective checkpointing.
  - Measured on the debug model (4 × 4,096 tokens, CPU): peak memory went
    from 24.8 to 17.5 GB.
  - `training_fsdp_ep.yaml` now uses 2,048. `estimate_rank_memory` accounts
    for it, which brings the 16 × 80 GB plan down from 78.1 to 71.2 GiB per
    rank.
- **Second-touch admission for the expert cache**
  (`Admission::SecondTouch`, `--admit second`). A first miss runs on the CPU
  and only records the key in a bounded ghost list; a second miss admits the
  expert.
  - Measured on the debug model with an 8 MiB VRAM cache: PCIe uploads went
    from 400.1 to 180.6 MiB, evictions from 1,653 to 728, and the hit rate
    from 34.1 % to 39.1 %.
  - Logits stay bit-identical under either policy.
- `deferred` and `admit` fields in the runtime's expert-cache statistics.

### Changed
- The version is now 0.2.0 everywhere (Python, CMake, Cargo, CITATION).

## [0.1.0] - 2026-12-11

First public cut. Everything below is implemented and covered by tests. No
60B weights were trained (see "Known limitations").

### Architecture and accounting
- PyTorch implementation of PROMETHEUS-60B. It has 48 layers, hidden 4096,
  GQA 32/8 with head_dim 128, and 2 dense layers (FFN 14,336). The other 46
  layers are MoE with 312 routed experts of width 320, top-4 routing and 2
  shared experts. YaRN RoPE (θ = 1e6, factor 8 over 32,768 tokens) reaches
  262,144 positions. The LM head is untied.
- Exact parameter accounting: **60,465,563,664 total** and **3,510,061,072
  active per token (non-embedding)**. Three methods agree on this count: the
  analytic formula, a meta-device module tree and an independent recount.
- The brief's literal dimensions (64 experts × 2,048 width) give 80.03B total
  and 9.32B active, not 60B/3.5B. They are kept as `SPEC_LITERAL` and pinned by
  a test. See `docs/ARCHITECTURE.md` §2.
- Router load balancing without an auxiliary loss. A non-gradient bias term
  shifts top-k selection, while gate values still come from the unshifted
  scores. A sequence-level z-loss is also applied. The proportional update
  uses relative error, `rate · (E·load − 1)`, so the rate is on the same
  scale as the DeepSeek-V3 sign rule, which is also available.
- Agentic special tokens (ChatML, reasoning, `tool_call` and `tool_response`
  tags) are exported into GGUF metadata.

### Training
- `prometheus.training.pretrain` is an end-to-end loop. It reads packed
  memory-mapped data, masks targets that cross document boundaries or fall on
  padding, and supports grad accumulation and bf16 autocast on CUDA. It also
  supports selective and full activation checkpointing. Each step clips the
  global gradient norm, uses a Muon/AdamW hybrid optimizer with warmup + cosine
  scheduling, and runs a synchronized router-bias update. Metrics go to JSONL,
  and per-rank checkpoints resume bit-exactly.
- FSDP2 × expert parallelism on a `[dp_shard, ep]` device mesh. Tokens are
  dispatched with a differentiable all-to-all. Experts are FSDP-sharded over
  `dp_shard` and all other parameters over the world. Expert gradients are
  rescaled by 1/ep, and the global norm accounts for EP.
- Muon handles FSDP2 correctly. 2-D shards are gathered for Newton–Schulz;
  expert stacks sharded on dim 0 are processed locally.
- GRPO with verifiable rewards. Rewards come from format, compile, unit-test
  and Lean proof verifiers. The loss is PPO-clip with a k3 KL term against a
  frozen reference model.

### Runtime (C++20)
- GGUF v3 memory-mapped loader (`mmap` / `CreateFileMapping`). Includes Q8_0
  and Q4_0 AVX2/FMA kernels, NEON kernels and scalar fallbacks.
- Persistent thread pool with generation-tagged work tickets.
- Quantized Q8_0 KV cache, an exact f32 mode and a residency planner.
- LRU expert cache with a host-staging backend and a CUDA backend. The CUDA
  backend loads the driver API and NVRTC at run time, so no CUDA toolkit is
  needed to build.
- The coalesced CUDA Q4_0/Q8_0 GEMV gives every block to 4 lanes; previously
  each lane read a whole block. The Q4_0 GEMV went from 31.6 to 228–235 GB/s
  on an RTX 4060 (measured).

### Agent (Rust)
- Streaming protocol parser that tolerates tags split across chunk boundaries.
- Sandboxed tools: read, write, patch, search, run_command and git_diff. The
  sandbox enforces a path jail, an environment allow-list, timeouts and output
  caps.
- Multi-language repository map, loop and oscillation detection, context
  compaction and compile/test verifiers.

### Fixed
- `HybridMuonAdamW` stored `grad_clip` but never applied it. It now clips the
  global norm, including DTensor and EP shards.
- A padding query had an attention row that was entirely `-inf`. Softmax
  turned it into NaN, and `0 · NaN` then contaminated every gradient. Padding
  queries now attend to themselves.
- The proportional router-bias rule had a step size that shrank with `1/E`.
  With E=12 and rate 1e-3 it did almost nothing.
- GRPO padded each group to its own maximum length but stacked all groups
  together, so prompts whose completions differed in length crashed
  `torch.stack`. Padding is now global, and `zero_variance_groups` is
  reported.
- `estimate_rank_memory` modelled an older layout with experts replicated
  across `dp_shard`. It now matches `parallelize_model` and includes
  gradients, the all-gather peak and logits.
- The sandbox environment allow-list lacked `ProgramFiles(x86)` and related
  variables, so MSVC linking failed inside the agent sandbox.

### Known limitations
- The 60B model has not been trained. All learning results come from the tiny
  (0.82M) and debug (139.5M) configurations on CPU.
- Multi-process FSDP2/EP was verified with 2–4 gloo processes on CPU. It has
  not been run on a GPU cluster.
- Pipeline and tensor parallelism are planned and validated by
  `ParallelPlan`, but the training loop does not execute them.
- Triton has no Windows wheel. Its grouped-GEMM kernel ships with a
  numerically equivalent PyTorch fallback, and only the fallback has been run.
