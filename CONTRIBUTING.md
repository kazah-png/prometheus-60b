# Contributing to PROMETHEUS-60B

Thanks for helping. This repository has one rule that overrides everything
else: **every number must be reproducible from code in this repository.**

## Ground rules

1. **No fabricated results.** Never add benchmark scores, loss curves,
   throughput or memory figures that a script in this repo cannot reproduce.
   - Label each figure as *measured* (and give host, model file, step count
     and context length) or as *derived*.
   - A derived figure is arithmetic on measured bandwidths or exact parameter
     counts, and must say so.
2. **Parameter math is a contract.**
   - Any change to `prometheus/model/config.py` must keep
     `scripts/verify_60b_math.py` passing.
   - It must also keep `tests/test_parameter_count.py` passing, which requires
     60.0B ± 0.5B total and 3.5B ± 0.2B active.
   - If you change the architecture on purpose, update the tables in
     `README.md` and `docs/ARCHITECTURE.md` in the same PR.
3. **No placeholders.** Do not commit empty files, `TODO`-only stubs or
   functions that `raise NotImplementedError` on a path the docs describe as
   working. Unimplemented features must be described as unimplemented.
4. **Rewards must be verifiable.**
   - New RLVR signals must come from deterministic programs: compilers, test
     runners, proof checkers or schema validators.
   - A missing toolchain scores 0 and is reported as `skipped`. It never counts
     as a pass.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pyyaml pytest
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel
(cd agent_rust && cargo build)
```

On Windows, configure CMake from a "x64 Native Tools" prompt, or add
`-G Ninja` after running `vcvars64.bat`.

## Before opening a PR

```bash
make verify        # parameter math
make test-python   # pytest (builds the C++ runtime first)
make test-cpp      # CTest
make test-rust     # cargo fmt --check, clippy -D warnings, cargo test
```

The GPU tests run only when a CUDA driver and NVRTC are present. Set
`PROMETHEUS_NVRTC=/path/to/libnvrtc.so` (or `nvrtc64_*.dll`) if NVRTC is not on
the loader path. CI runs without a GPU, so say in the PR whether you ran the
GPU tests locally and on which card.

## Style

- **Python:** the `ruff` configuration in `pyproject.toml` (120 columns), type
  hints on public functions, and docstrings that explain *why*.
- **C++:** C++20, `-Wall -Wextra` / `/W4` clean, and also clean under clang.
  CI builds with GCC, Clang and MSVC, and cross-compiles for aarch64.
- **Rust:** `cargo fmt` and `cargo clippy -- -D warnings`, with no `unsafe`
  in the agent.
- **Tests:** each bug fix comes with a regression test that fails without the
  fix.

### Writing the reasoning tag in source files

Some editors and tools rewrite the literal opening reasoning tag. In code,
build it from parts:

- Python: `"<" + "think>"`
- Rust: `concat!("<", "think", ">")`

You can also import the existing constants (`THINK_OPEN` in
`prometheus/training/verifiers.py` and `agent_rust/src/protocol.rs`). After
editing, grep the file for the tag.

## Commit messages

Use the imperative mood and a short subject line. Wrap the body at 72
columns, and explain the motivation and how you verified the change.
