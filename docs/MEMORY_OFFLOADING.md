# Memory tiers and expert offloading

The routed experts are **93.3 %** of PROMETHEUS-60B's parameters (56.43B of
60.47B), but each token touches only 4 of 312 per layer. The C++ runtime
(`runtime_cpp/`) exploits that sparsity to run on machines whose VRAM is far
smaller than the model.

Every figure on this page is labelled:

- **measured**: produced on this repository's dev host (i5-12400F, 6C/12T,
  AVX2; RTX 4060 8 GB, sm_89; 32 GB DDR5; Windows) by a command you can re-run;
- **derived**: arithmetic on exact parameter counts and measured bandwidths.

The 60B model has never been run, because no trained weights exist. Every 60B
throughput figure below is therefore *derived*.

## 1. Tiers

```mermaid
flowchart LR
    subgraph disk["GGUF file (mmap, zero-copy)"]
        W[all tensors]
    end
    subgraph host["Host RAM / page cache"]
        R["resident set ≈ 4.03B params<br/>attention · norms · routers · shared experts · embeddings · LM head"]
        X["routed experts 56.43B params<br/>(14,352 experts × 2.11 MiB at Q4_0)"]
    end
    subgraph gpu["VRAM"]
        C["LRU expert cache<br/>(budget = VRAM − resident plan − KV − reserve)"]
    end
    W --> R
    W --> X
    X -- "miss: upload gate/up/down (cuMemcpyHtoD)" --> C
    C -- "hit: SwiGLU on GPU (NVRTC GEMV)" --> OUT((expert output))
    X -- "no cache: SwiGLU on CPU (AVX2/NEON Q4_0·Q8_0)" --> OUT
```

| tier | contents | implementation |
|---|---|---|
| file | every tensor | `GGUFFile` maps the file read-only (`mmap` / `CreateFileMapping`). Tensor descriptors are parsed in place, and `TensorView`s point straight into the mapping. |
| host | resident set + all routed experts | Pages are faulted in on first touch. The OS page cache decides what stays in RAM. |
| VRAM | LRU cache of routed experts | `ExpertCache`. The key is `(layer, expert)`; misses upload gate/up/down and evict least-recently-used entries until the new expert fits. |

Before mapping, the loader rejects embedded NULs in the supplied path
rather than opening a truncated prefix. It verifies the opened file's
type (regular on POSIX, disk/non-directory on Windows) and positive,
representable size before narrowing to the mapping length. POSIX opens
with nonblocking semantics so a FIFO without a writer cannot block
before the descriptor type check, and marks the descriptor close-on-exec.
This does not make the reader a concurrent file snapshot: callers must
keep the backing file stable while mapped. Fourteen byte-patterned
regular files, 42 embedded-NUL aliases, a valid GGUF with an ambiguous
path, empty/directory/missing paths and a bounded POSIX FIFO regression
exercise this contract without trained weights.

The loader validates the complete tensor extent before constructing a view:
dimensions must be positive with a representable element count, quantized
rows must contain whole blocks, and the aligned data start, relative offset
and payload must all fit in the mapped file. These checks cover malformed
descriptors, not model authenticity. The C++ regression suite exercises
small independent GGUF fixtures, including an exact end-of-file boundary
and rejected truncated or inconsistent descriptors.

The complete descriptor inventory must also describe disjoint tensor
payloads. After the individual bounds checks, a private offset-ordered
scan rejects equal-start, nested or partially overlapping data spans.
Public descriptor order, aligned gaps and exact end-of-file payloads
remain supported; padding bytes are not counted as tensor data. This
is consistent with the separate aligned data in the
[GGUF format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
and the [reference reader](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp),
which imposes an even stricter sequential layout. The reader does not
introduce that extra restriction on ordering or contiguity here.
An independent byte-occupancy oracle covers 391 header layouts over
32-, 64- and 128-byte alignments and F32, F16, Q4_0 and Q8_0 payloads.
Accepted fixtures check original order, shapes, byte accounting and
exact mapped bytes; only inert synthetic data is used.

The header reader also rejects duplicate metadata keys and tensor names
rather than allowing one record to overwrite another. It distinguishes
NUL bytes in identifiers (rejected) from NUL bytes in string values
(preserved). Metadata keys are limited to 65,535 bytes before allocating
their strings and require nonempty lowercase ASCII alphanumeric runs
separated by underscores or dots, including numeric components such as
`general.base_model.0.name`. Tensor names must contain 1–64 encoded bytes;
multibyte names use the byte count, not the character count. Names must
also contain complete [RFC 3629 UTF-8](https://www.rfc-editor.org/rfc/rfc3629)
scalar encodings, excluding overlong sequences, surrogate encodings and
code points beyond U+10FFFF. Valid bytes are retained exactly, without
normalization. String values keep their existing length limit and
byte-preserving behavior, including opaque token fragments; this is
identifier validation, not a strict UTF-8 check of the entire container.
Independent fixtures cover 1,025 valid names, including a 64-byte name of
four-byte scalars, and 306 malformed sequence placements.
Boolean fields must be 0 or 1; `general.alignment`, if
present, must be UINT32 and satisfy the existing power-of-two check.
Array element types are checked even for zero elements, and the minimum
encoded size must fit the remaining mapped bytes before the vector is
reserved. This follows the [GGUF v3 format](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
within the reader's existing size and nesting limits. The fixtures
verify acceptance of empty and nested arrays, preservation of descriptor
order and rejection of malformed records; these checks do not certify
weights or replace a full format validator.

Use `prometheus-run inspect file.gguf --header-only` to report the
validated container metadata, tensor descriptors and byte totals without
interpreting the model-specific hyperparameters or calculating a residency
plan. This is useful for examining independently constructed headers and
incomplete metadata: the ordinary GGUF structural checks are unchanged,
including payload extents. The mode still respects the usual 24-row tensor
display limit and `--all`; it explicitly prints that model-specific checks
were not run. It is not a model validity certificate. Ordinary inspection
without the flag retains its existing behavior, including the Prometheus
residency report when its architecture is declared.

For a compact machine-readable diagnostic, use
`prometheus-run inspect file.gguf --header-only --summary-json`.
The single JSON object (schema 1) records the container version,
alignment, exact file byte size and data offset, metadata and tensor
counts, exact aggregate tensor bytes and bytes by the admitted data
types. `unassigned_data_bytes` is the part of the serialized data
region not covered by the validated nonoverlapping tensor extents
(including alignment gaps and any trailing bytes). It is not a
claim that those bytes are empty or safe to remove. The summary
intentionally excludes paths, metadata keys/values, tensor identifiers,
individual descriptors and payload contents; `model_specific_checks`
is false. The underlying reader still validates the entire container
before printing anything. Incompatible `--all`, `--ctx` and
`--vram-mb` options or absence of `--header-only` fail without
a JSON object. The existing text inspection behavior is unchanged.

For human-readable `prometheus-run inspect` output, metadata strings
(including array elements), tensor labels and the input path are quoted.
Printable ASCII is retained except for quotes and backslashes, which
are escaped; other encoded bytes use fixed-width `\xHH` escapes.
Thus arbitrary string bytes, line breaks and terminal controls do not
become literal output characters in these fields. This is diagnostic
byte notation, not JSON or a change to the metadata, tensor lookup,
or file mapping. The independent C++ fixture checks every byte value,
nested strings, unchanged identifiers and distinct literal escape
spellings. A separate CLI fixture checks the exact rendered bytes
without loading a model or running inference.

Array diagnostics show at most eight immediate elements by default at
each level. The C++ `GGUFValue::to_string(max_items)` overload applies
the same caller-selected limit to every displayed nested array; zero
shows only the full-size omission marker for a nonempty array. Empty
arrays remain `[]`. This is a per-array presentation limit, not a byte
budget or a restriction on parsed values.

Numeric metadata diagnostics use the classic locale, with enough
significant decimal digits to recover every finite stored binary64
value exactly (binary32 inputs are already stored as binary64).
Negative zero is written as `-0`, infinities as `inf` or `-inf`,
and any NaN as `nan` without claiming to serialize its payload.
Integer fields retain their full decimal extent and cannot acquire
locale-specific grouping separators. An explicit separator follows
every metadata key, even past the display-column width. These are
human-readable diagnostics rather than typed JSON or a serialization
of every floating-point bit pattern. Raw-bit seeded tests exercise
both input precisions under a custom decimal/grouping locale;
an inert CLI header checks long labels, adjacent finite values and
special values.

### What runs where today

| computation | device |
|---|---|
| routed experts in the VRAM cache (`--cuda-experts`) | **GPU** (NVRTC-compiled GEMV + SiLU·mul) |
| routed experts without a cache | CPU (SIMD kernels, persistent thread pool) |
| attention, KV cache, norms, router, shared experts, dense layers, LM head | **CPU** |

> **Known gap.** `plan_residency` already classifies the resident set and
> computes how much VRAM it needs (`prometheus-run inspect --vram-mb N`).
> However, the engine does **not** yet execute attention or the shared
> experts on the GPU. Moving that resident set to the GPU, together with a
> device-side KV cache, is the next step for the CUDA backend. Until then the
> GPU accelerates the routed experts only.

## 2. Quantisation formats

| format | block | bytes / weight | used for |
|---|---|---:|---|
| F32 | — | 4 | norms, router (selection must be exact), RoPE table |
| F16 | — | 2 | optional |
| Q8_0 | 32 values + fp16 scale | 34/32 = 1.0625 | weights, KV cache, activations in fast mode |
| Q4_0 | 32 nibbles + fp16 scale | 18/32 = 0.5625 | weights (default for experts) |

The Python reference codecs in `prometheus/quantization/quantize_gguf.py` are
bit-compatible with the C++ kernels. The AWQ calibration in
`awq_calibration.py` searches per-input-channel scales that minimise the
quantised output error before export.

### Accuracy of the runtime (measured)

These runs export debug and tiny PyTorch models to GGUF and compare logits
(`tests/test_cpp_runtime.py`):

| mode | weights | max \|Δlogit\| vs PyTorch |
|---|---|---:|
| exact (`--kv f32 --exact`) | F32 / Q8_0 / Q4_0 (dequantised reference) | ≈ 1e-7 |
| fast (Q8_0 KV + Q8_0 activations) | Q8_0 / Q4_0 | 1e-3 … 4e-2 |
| experts in VRAM vs CPU (debug model) | Q4_0 | 1.8e-7 |

The larger fast-mode differences come from top-k flips. When the router margin
between the 4th and 5th expert is tiny (1.75e-4 was measured), activation
quantisation can change which expert is selected.

## 3. Measured kernel and transfer bandwidth

Commands: `prometheus-run bench-kernels`, `bench-cuda --mb 256` and
`bench <gguf> --n 128` (3 repetitions each).

| quantity | result |
|---|---:|
| CPU Q4_0 GEMV (AVX2, 12 threads) | 22.6–23.4 GB/s |
| GPU Q4_0 GEMV (RTX 4060, coalesced kernel) | 228–235 GB/s (≈ 85 % of the 272 GB/s spec) |
| GPU Q4_0 GEMV, first kernel version (one lane per block) | 31.6 GB/s |
| host → device, pinned | 12.8 GB/s |
| host → device, pageable | 9.5–11.0 GB/s |

### Debug model (139.5M params, Q4_0 GGUF, 128 decode steps)

| configuration | tok/s (measured) | expert-cache hit rate | uploaded |
|---|---:|---:|---:|
| CPU, 12 threads | 113–209 | — | — |
| CPU, 1 thread | 50–66 | — | — |
| CUDA experts, 8 MiB LRU | 147–158 | 34.1 % | 400 MiB |
| CUDA experts, 64 MiB LRU | 182–191 | 95.4 % | 27.8 MiB |

The ranges are wide because the host carried 60–70 % background CPU load
during part of the measurements. The best-of-3 values are the ones least
affected. On a model this small, per-call overheads dominate GPU time, so the
debug numbers say nothing about 60B throughput.

## 4. Sizing the 60B model (derived)

Per-token decode traffic at Q4_0:

| item | bytes per token |
|---|---:|
| active routed experts: 4 × 46 layers × 3·4096·320 × 0.5625 | 407 MB |
| resident active weights (attention, dense, shared, router, LM head) | 1.92 GB |
| Q8_0 KV read at 4k / 32k / 262k context | 0.43 / 3.42 / 27.4 GB |

Static footprint:

| item | size |
|---|---:|
| resident set at Q4_0 (4.03B params) | 2.11 GiB |
| all routed experts at Q4_0 | 29.56 GiB (Q8_0: 55.8 GiB) |
| one expert at Q4_0 | 2.11 MiB |
| Q8_0 KV cache at 32k / 128k / 262k | 3.19 / 12.75 / 25.5 GiB |

### Throughput ceilings (derived, upper bounds)

Take a single RTX 4060 with the resident set and KV in VRAM (the target
design), routed experts computed on the CPU at the measured 23 GB/s, and
everything serial with perfect bandwidth:

- experts on CPU: 407 MB / 23 GB/s ≈ 17.7 ms;
- resident set on GPU: 1.92 GB / 228 GB/s ≈ 8.4 ms;
- KV at 4k: ≈ 1.9 ms → **≤ ≈ 36 tok/s**; at 32k: ≈ 15 ms → **≤ ≈ 24 tok/s**.

These are ceilings for the *target* design, not predictions of the current
engine. Today attention runs on the CPU, so it would be slower.

Uploading every miss over PCIe (407 MB / 12.8 GB/s ≈ 32 ms) costs more than
computing it on the CPU. On small-VRAM cards the cache is therefore only worth
it for experts with temporal locality.

### Admission policy (`--admit always|second`)

| policy | miss behaviour |
|---|---|
| `always` (default) | every miss uploads the expert and evicts LRU entries |
| `second` | The first miss only records the expert's key in a bounded "ghost" list, sized at twice the number of experts that fit in the budget plus 16. The expert runs on the CPU from the mmap. A second miss while the key is still remembered admits it. |

One-off experts therefore never evict experts that are being reused, and PCIe
bandwidth is spent only on experts with demonstrated temporal locality. The
choice of policy never changes the logits: `test_synthetic_model` checks
bit-exact equality.

Measured on the debug model (128 decode steps, `--cuda-experts`). The counters
are deterministic:

| cache budget | policy | PCIe uploads | evictions | CPU-served first touches | hit rate |
|---|---|---:|---:|---:|---:|
| 8 MiB (≪ working set) | always | 400.1 MiB | 1,653 | 0 | 34.1 % |
| 8 MiB | **second** | **180.6 MiB** | **728** | 799 | **39.1 %** |
| 32 MiB (working set fits) | always | 27.8 MiB | 0 | 0 | 95.4 % |
| 32 MiB | second | 26.8 MiB | 0 | 117 | 91.0 % |

- **Use `second`** when the VRAM cache is much smaller than the experts'
  working set. This is the 60B-on-8 GB case, where about 5 % of experts fit.
- **Use `always`** when the working set fits, because `second` then only adds
  a warm-up of CPU-served first touches.
- On the debug model, tokens/s varied between 88 and 137 under both policies,
  because kernel-launch overhead and background load dominate at that size.
  No throughput gain is claimed from these runs.

### Host RAM

The routed experts need 29.6 GiB at Q4_0.

- **64 GB host:** comfortable; the whole expert tier stays in the page cache.
- **32 GB host:** the expert tier does not fit next to the OS and the resident
  set. Pages get evicted and re-read from disk. At NVMe speeds of 3–7 GB/s,
  407 MB of mostly-missed experts per token caps decode at roughly 7–17 tok/s
  (derived), and lower under real access patterns. Use Q3-class quantisation
  (not implemented here) or 64 GB.

### VRAM budget for the expert cache (derived, 32k context, Q8_0 KV)

| GPU | resident set | KV 32k | reserve | LRU cache | experts cached |
|---|---:|---:|---:|---:|---:|
| RTX 4060 8 GB | 2.11 GiB | 3.19 GiB | ~1.1 GiB | ~1.6 GiB | ~770 / 14,352 (5 %) |
| RTX 4090 24 GB | 2.11 GiB | 3.19 GiB | ~1.1 GiB | ~17.6 GiB | ~8,500 (60 %) |
| H100 80 GB | 2.11 GiB | 3.19 GiB | ~1.1 GiB | all experts fit (29.6 GiB) | 100 % |

How useful the cache is depends on how strongly the trained router reuses
experts across consecutive tokens. That can only be measured once weights
exist. Run `prometheus-run bench <gguf> --cuda-experts --expert-cache-mb N`
and read the reported hit rate.

## 5. Reproducing

```bash
python scripts/export_gguf.py --preset debug --type q4_0 --out build/debug_q4_0.gguf
build/prometheus-run inspect build/debug_q4_0.gguf --vram-mb 64 --ctx 4096
build/prometheus-run bench build/debug_q4_0.gguf --n 128
build/prometheus-run bench build/debug_q4_0.gguf --n 128 --cuda-experts --expert-cache-mb 64
build/prometheus-run bench-kernels --mb 256
build/prometheus-run bench-cuda --mb 256        # needs an NVIDIA driver; set PROMETHEUS_NVRTC if NVRTC is not on PATH
```
