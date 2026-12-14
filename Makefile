# PROMETHEUS-60B developer entry points.
#
#   make verify       parameter math (60B total / 3.5B active) + audit
#   make test         everything below
#   make test-python  pytest (builds the C++ runtime first so its tests run)
#   make build-cpp    CMake + Ninja/Make build of runtime_cpp
#   make test-cpp     CTest (unit tests, selftest, info)
#   make test-rust    cargo fmt --check, clippy -D warnings, cargo test
#   make export-gguf  export the debug model to build/debug_q4_0.gguf
#   make bench        decode benchmark of the debug GGUF (numbers are host-specific)
#   make pretrain-smoke  60-step CPU pre-training smoke run of the tiny MoE
#   make figures      re-run experiments/benchmarks and redraw docs/assets/figures (needs matplotlib)
#
# Override tools on the command line, e.g. `make test PYTHON=python3.11`.

PYTHON    ?= python3
CMAKE     ?= cmake
CTEST     ?= ctest
CARGO     ?= cargo
BUILD_DIR ?= build
BUILD_TYPE ?= Release
JOBS      ?= $(shell nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

RUN_BIN := $(BUILD_DIR)/prometheus-run

.PHONY: all verify test test-python build-cpp test-cpp test-rust export-gguf bench pretrain-smoke figures clean help

all: verify build-cpp test

help:
	@sed -n '2,14p' Makefile

verify:
	$(PYTHON) scripts/verify_60b_math.py
	$(PYTHON) -m prometheus.eval.parameter_audit --config configs/prometheus_60b_a3_5b.yaml

build-cpp:
	$(CMAKE) -S . -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)
	$(CMAKE) --build $(BUILD_DIR) --parallel $(JOBS)

test-cpp: build-cpp
	$(CTEST) --test-dir $(BUILD_DIR) --output-on-failure

test-python: build-cpp
	$(PYTHON) -m pytest tests

test-rust:
	cd agent_rust && $(CARGO) fmt --check
	cd agent_rust && $(CARGO) clippy --all-targets -- -D warnings
	cd agent_rust && $(CARGO) test

test: verify test-cpp test-python test-rust

export-gguf:
	$(PYTHON) scripts/export_gguf.py --preset debug --type q4_0 --out $(BUILD_DIR)/debug_q4_0.gguf

bench: build-cpp export-gguf
	$(RUN_BIN) bench $(BUILD_DIR)/debug_q4_0.gguf --n 128
	$(RUN_BIN) bench-kernels --mb 256

pretrain-smoke:
	$(PYTHON) -m prometheus.training.pretrain --model-config tiny --steps 60 --seq-len 128 \
		--micro-batch-size 4 --out-dir runs/tiny --no-resume

figures: build-cpp export-gguf
	$(PYTHON) scripts/collect_runtime_measurements.py --repeats 5
	$(PYTHON) scripts/make_figures.py --collect
	cd agent_rust && $(CARGO) build --release
	$(PYTHON) scripts/make_terminal_demo.py

clean:
	$(CMAKE) -E rm -rf $(BUILD_DIR) runs
	cd agent_rust && $(CARGO) clean
