// prometheus-run: CLI for the PROMETHEUS hybrid CPU/GPU MoE runtime.
//
//   prometheus-run info
//   prometheus-run inspect  model.gguf [--header-only [--summary-json]] [--vram-mb 8192] [--ctx 32768]
//   prometheus-run forward  model.gguf --tokens 1,2,3 [--kv f32|q8_0] [--exact] [--expert-cache-mb N] [--json]
//   prometheus-run generate model.gguf --tokens 1,2,3 --n 16
//   prometheus-run selftest [--dir DIR]
//   prometheus-run bench-kernels [--mb 256]
//   prometheus-run bench    model.gguf [--n 64] [--expert-cache-mb N] [--cuda-experts] [--admit always|second]
//   prometheus-run bench-cuda [--mb 256]
//
// Every number printed by `bench*` is measured on the executing machine at run
// time; nothing is hard-coded.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <locale>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "cuda_backend.hpp"
#include "engine.hpp"
#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "moe_offload.hpp"
#include "tensor.hpp"

using namespace prometheus;
namespace fs = std::filesystem;

namespace {

struct Args {
    std::string cmd;
    std::vector<std::string> pos;
    std::map<std::string, std::string> opt;
    bool flag(const std::string& k) const { return opt.count(k) != 0; }
    std::string get(const std::string& k, const std::string& d = "") const {
        auto it = opt.find(k);
        return it == opt.end() ? d : it->second;
    }
    double num(const std::string& k, double d) const { return flag(k) ? std::stod(get(k)) : d; }
};

Args parse(int argc, char** argv) {
    Args a;
    if (argc > 1) a.cmd = argv[1];
    for (int i = 2; i < argc; ++i) {
        std::string s = argv[i];
        if (s.rfind("--", 0) == 0) {
            const std::string key = s.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                a.opt[key] = argv[++i];
            } else {
                a.opt[key] = "1";
            }
        } else {
            a.pos.push_back(s);
        }
    }
    return a;
}

std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
        if (!item.empty()) out.push_back(std::stoi(item));
    return out;
}

double mib(size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); }

EngineOptions engine_options(const Args& a) {
    EngineOptions o;
    o.kv_precision = a.get("kv", "q8_0") == "f32" ? KVPrecision::F32 : KVPrecision::Q8_0;
    o.quantize_activations = !a.flag("exact");
    o.expert_cache_bytes = static_cast<size_t>(a.num("expert-cache-mb", 0) * 1024 * 1024);
    o.cuda_experts = a.flag("cuda-experts");
    const std::string admit = a.get("admit", "always");
    if (admit != "always" && admit != "second") throw std::invalid_argument("--admit must be 'always' or 'second'");
    o.cache_admission = admit == "second" ? Admission::SecondTouch : Admission::Always;
    o.max_tokens = static_cast<int64_t>(a.num("max-tokens", 4096));
    o.n_threads = static_cast<int>(a.num("threads", 0));
    o.record_routing = a.flag("trace");
    return o;
}

void print_offload(std::ostream& os, const Engine& e) {
    if (!e.expert_cache()) return;
    const auto& s = e.expert_cache()->stats();
    os << "expert cache [" << e.expert_cache()->backend().name() << "]: hits=" << s.hits << " misses=" << s.misses
       << " evictions=" << s.evictions << " bypass=" << s.bypasses << " deferred=" << s.deferred
       << " admit=" << (e.expert_cache()->admission() == Admission::SecondTouch ? "second" : "always")
       << " hit_rate=" << std::fixed
       << std::setprecision(3) << s.hit_rate() << " uploaded=" << std::setprecision(2) << mib(s.bytes_uploaded)
       << " MiB resident=" << e.expert_cache()->resident() << "\n";
}

// ---------------------------------------------------------------------------
int cmd_info() {
    const auto f = kernels::detect_cpu();
    std::cout << "prometheus-run (C++20)\n";
    std::cout << "cpu: " << f.summary() << "\n";
    std::cout << "threads: " << std::thread::hardware_concurrency() << "\n";
    const CudaInfo& ci = cuda_info();
    if (ci.available) {
        std::cout << "cuda: " << ci.device << " (sm_" << ci.cc_major << ci.cc_minor << "), " << std::fixed
                  << std::setprecision(0) << mib(ci.total_mem) << " MiB total, " << mib(ci.free_mem)
                  << " MiB free, kernels JIT-compiled via " << ci.nvrtc << "\n";
    } else {
        std::cout << "cuda: unavailable (" << ci.reason << ")\n";
    }
    return 0;
}

// A small diagnostic of an already validated container. Do not emit
// its path, metadata values, tensor names or individual descriptors.
int print_container_summary(const GGUFFile& f) {
    const auto by_type = f.bytes_by_type();
    const size_t data_bytes = f.file_size() - f.data_offset();
    size_t tensor_bytes = 0;
    for (const auto& [_, bytes] : by_type) {
        if (bytes > data_bytes - tensor_bytes)
            throw std::runtime_error("container summary exceeds data extent");
        tensor_bytes += bytes;
    }
    std::ostringstream report;
    report.imbue(std::locale::classic());
    report << "{\"schema\":1,\"version\":" << f.version()
           << ",\"alignment\":" << f.alignment()
           << ",\"file_bytes\":" << f.file_size()
           << ",\"data_offset\":" << f.data_offset()
           << ",\"metadata_count\":" << f.metadata().size()
           << ",\"tensor_count\":" << f.tensors().size()
           << ",\"tensor_bytes\":" << tensor_bytes
           << ",\"unassigned_data_bytes\":" << data_bytes - tensor_bytes
           << ",\"bytes_by_type\":{";
    bool first = true;
    for (const auto& [type, bytes] : by_type) {
        // These are static names of the four admitted types, never
        // identifiers or text from the input.
        if (!first) report << ",";
        report << "\"" << type << "\":" << bytes;
        first = false;
    }
    report << "},\"model_specific_checks\":false}\n";
    std::cout << report.str();
    return 0;
}

int cmd_inspect(const Args& a) {
    if (a.pos.empty()) throw std::runtime_error("inspect: missing model path");
    if (a.flag("summary-json") &&
        (!a.flag("header-only") || a.flag("all") || a.flag("vram-mb") || a.flag("ctx")))
        throw std::runtime_error("--summary-json requires --header-only without --all, --vram-mb or --ctx");
    GGUFFile f(a.pos[0]);
    if (a.flag("summary-json")) return print_container_summary(f);
    std::cout << "file      : " << quote_gguf_text(f.path()) << " (" << std::fixed << std::setprecision(2) << mib(f.file_size())
              << " MiB)\n";
    std::cout << "version   : " << f.version() << "  alignment=" << f.alignment() << "  data_offset=" << f.data_offset()
              << "\n";
    std::cout << "metadata  : " << f.metadata().size() << " keys\n";
    for (auto& [k, v] : f.metadata()) std::cout << "  " << std::left << std::setw(48) << k << " " << v.to_string() << "\n";
    std::cout << "tensors   : " << f.tensors().size() << "\n";
    size_t shown = 0;
    for (auto& name : f.tensor_order()) {
        const auto& t = f.tensor(name);
        if (shown++ < 24 || a.flag("all")) {
            std::ostringstream shape;
            for (size_t i = 0; i < t.shape.size(); ++i) shape << (i ? "x" : "") << t.shape[i];
            std::cout << "  " << std::left << std::setw(36) << quote_gguf_text(name) << " " << std::setw(6) << type_name(t.type)
                      << std::setw(18) << shape.str() << std::right << std::setw(12) << t.nbytes << " B\n";
        }
    }
    if (shown > 24 && !a.flag("all")) std::cout << "  ... (" << shown - 24 << " more, use --all)\n";
    for (auto& [ty, b] : f.bytes_by_type()) std::cout << "  bytes[" << ty << "] = " << b << "\n";
    // Container inspection can succeed without claiming that the contents
    // are a complete model. All GGUFFile validation above still applies.
    if (a.flag("header-only")) {
        std::cout << "header-only: model-specific checks not run\n";
        return 0;
    }
    if (f.get_str("general.architecture", "") == "prometheus") {
        const HParams hp = HParams::from_gguf(f);
        std::cout << "hparams   : " << hp.summary() << "\n";
        const double vram_mb = a.num("vram-mb", 8192);
        const int64_t ctx = static_cast<int64_t>(a.num("ctx", 32768));
        KVCacheConfig kc;
        kc.n_layers = hp.n_layers;
        kc.n_kv_heads = hp.n_kv_heads;
        kc.head_dim = hp.head_dim;
        kc.max_tokens = 16;
        PagedKVCache probe(kc);
        const size_t kv_bytes = probe.bytes_per_token() * static_cast<size_t>(ctx);
        const auto plan = plan_residency(f, static_cast<size_t>(vram_mb * 1024 * 1024), kv_bytes);
        std::cout << "residency (vram=" << vram_mb << " MiB, ctx=" << ctx << ", kv=q8_0):\n" << plan.summary();
    }
    return 0;
}

int cmd_forward(const Args& a, bool generate) {
    if (a.pos.empty()) throw std::runtime_error("forward: missing model path");
    GGUFFile f(a.pos[0]);
    Engine e(f, engine_options(a));
    auto tokens = parse_tokens(a.get("tokens", "1"));
    std::vector<int> argmax;
    std::vector<float> logits;
    for (int t : tokens) {
        logits = e.forward(t);
        argmax.push_back(e.greedy_next(logits));
    }
    std::vector<int> generated;
    if (generate) {
        const int n = static_cast<int>(a.num("n", 16));
        int next = e.greedy_next(logits);
        for (int i = 0; i < n; ++i) {
            generated.push_back(next);
            logits = e.forward(next);
            next = e.greedy_next(logits);
        }
    }
    if (a.flag("json")) {
        std::cout << std::setprecision(9) << "{\"tokens\":[";
        for (size_t i = 0; i < tokens.size(); ++i) std::cout << (i ? "," : "") << tokens[i];
        std::cout << "],\"argmax\":[";
        for (size_t i = 0; i < argmax.size(); ++i) std::cout << (i ? "," : "") << argmax[i];
        std::cout << "],\"generated\":[";
        for (size_t i = 0; i < generated.size(); ++i) std::cout << (i ? "," : "") << generated[i];
        std::cout << "],\"logits_last\":[";
        for (size_t i = 0; i < logits.size(); ++i) std::cout << (i ? "," : "") << logits[i];
        std::cout << "],\"position\":" << e.position() << ",\"kv_bytes_per_token\":" << e.kv_cache().bytes_per_token();
        if (e.expert_cache()) {
            const auto& s = e.expert_cache()->stats();
            std::cout << ",\"offload\":{\"hits\":" << s.hits << ",\"misses\":" << s.misses
                      << ",\"evictions\":" << s.evictions << ",\"bytes_uploaded\":" << s.bytes_uploaded << "}";
        }
        std::cout << "}\n";
    } else {
        std::cout << "hparams: " << e.hparams().summary() << "\n";
        std::cout << "argmax per position:";
        for (int t : argmax) std::cout << ' ' << t;
        std::cout << "\n";
        if (generate) {
            std::cout << "generated:";
            for (int t : generated) std::cout << ' ' << t;
            std::cout << "\n";
        }
        std::cout << "kv cache: " << kv_precision_name(e.kv_cache().config().precision) << ", "
                  << e.kv_cache().bytes_per_token() << " B/token, " << e.kv_cache().pages_in_use() << " pages\n";
        print_offload(std::cout, e);
    }
    return 0;
}

// ---------------------------------------------------------------------------
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [ok]   " : "  [FAIL] ") << what << "\n";
    if (!ok) ++g_fail;
}

int cmd_selftest(const Args& a) {
    const fs::path dir = a.get("dir", (fs::temp_directory_path() / "prometheus_selftest").string());
    fs::create_directories(dir);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::cout << "cpu: " << kernels::detect_cpu().summary() << "\n";

    std::cout << "[kernels]\n";
    {
        bool ok = true;
        for (float v : {0.0f, 1.0f, -2.5f, 65504.0f, 1e-7f, 3.14159f}) {
            const float r = fp16_to_fp32(fp32_to_fp16(v));
            ok &= std::fabs(r - v) <= std::max(1e-3f * std::fabs(v), 6e-8f);
        }
        check(ok, "fp16 round-trip");
        std::vector<float> x(256), y(256);
        for (auto& v : x) v = nd(rng);
        for (auto& v : y) v = nd(rng);
        std::vector<BlockQ8_0> qx(8), qy(8);
        std::vector<BlockQ4_0> q4(8);
        kernels::quantize_row_q8_0(x.data(), qx.data(), 256);
        kernels::quantize_row_q8_0(y.data(), qy.data(), 256);
        kernels::quantize_row_q4_0(x.data(), q4.data(), 256);
        const float simd8 = kernels::dot_q8_0_q8_0(qx.data(), qy.data(), 256);
        const float ref8 = kernels::dot_q8_0_q8_0_scalar(qx.data(), qy.data(), 256);
        const float simd4 = kernels::dot_q4_0_q8_0(q4.data(), qy.data(), 256);
        const float ref4 = kernels::dot_q4_0_q8_0_scalar(q4.data(), qy.data(), 256);
        check(std::fabs(simd8 - ref8) < 1e-3f * (1 + std::fabs(ref8)), "Q8_0 x Q8_0 SIMD == scalar");
        check(std::fabs(simd4 - ref4) < 1e-3f * (1 + std::fabs(ref4)), "Q4_0 x Q8_0 SIMD == scalar");
        const float exact = kernels::dot_f32_scalar(x.data(), y.data(), 256);
        check(std::fabs(ref8 - exact) < 0.05f * (1 + std::fabs(exact)) + 0.5f, "Q8_0 dot close to f32 dot");
    }

    std::cout << "[synthetic GGUF + header inspection]\n";
    const std::string path = (dir / "synthetic_q8_0.gguf").string();
    SyntheticModelSpec spec;
    write_synthetic_model(path, spec);
    {
        GGUFFile f(path);
        check(f.version() == 3, "GGUF version 3");
        check(f.get_str("general.architecture", "") == "prometheus", "architecture = prometheus");
        check(f.tensor("blk.1.ffn_gate_exps.weight").shape == std::vector<int64_t>({8, 32, 64}),
              "expert tensor shape [8, 32, 64]");
        check(f.tensor("blk.0.attn_q.weight").type == GGMLType::Q8_0, "attention weights are Q8_0");
        check(f.data_offset() % 32 == 0, "data section 32-byte aligned");
        std::cout << "  tensors=" << f.tensors().size() << " size=" << f.file_size() << " B\n";

        std::cout << "[synthetic forward pass]\n";
        EngineOptions o;
        Engine e1(f, o);
        auto l1 = e1.prefill({1, 2, 3, 4, 5});
        Engine e2(f, o);
        auto l2 = e2.prefill({1, 2, 3, 4, 5});
        bool finite = std::all_of(l1.begin(), l1.end(), [](float v) { return std::isfinite(v); });
        check(static_cast<int>(l1.size()) == spec.vocab && finite, "logits finite, vocab-sized");
        check(l1 == l2, "forward is deterministic");
        o.kv_precision = KVPrecision::F32;
        o.quantize_activations = false;
        Engine e3(f, o);
        auto l3 = e3.prefill({1, 2, 3, 4, 5});
        float maxdiff = 0, maxabs = 0;
        for (size_t i = 0; i < l1.size(); ++i) {
            maxdiff = std::max(maxdiff, std::fabs(l1[i] - l3[i]));
            maxabs = std::max(maxabs, std::fabs(l3[i]));
        }
        std::cout << "  q8 KV+activations vs exact: max|dlogit|=" << maxdiff << " (max|logit|=" << maxabs << ")\n";
        check(maxdiff < 0.05f * (1.0f + maxabs), "quantised path tracks exact path");
        e1.rollback(2);
        auto again = e1.prefill({3, 4, 5});
        check(again == l1, "rollback + replay reproduces logits");

        std::cout << "[expert offload]\n";
        const size_t one = host_expert(f, 1, 0).bytes();
        o = EngineOptions{};
        o.expert_cache_bytes = one * 4;  // room for 4 of 16 routed experts
        Engine e4(f, o);
        auto l4 = e4.prefill({1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        Engine e5(f, EngineOptions{});
        auto l5 = e5.prefill({1, 2, 3, 4, 5, 1, 2, 3, 4, 5});
        check(l4 == l5, "LRU-cached experts give identical logits to mmap streaming");
        const auto& st = e4.expert_cache()->stats();
        check(st.hits + st.misses == 10ull * 2 * 2, "one lookup per (token, moe layer, top-k slot)");
        check(e4.expert_cache()->used_bytes() <= e4.expert_cache()->budget(), "cache respects byte budget");
        print_offload(std::cout, e4);
    }
    std::cout << (g_fail ? "SELFTEST FAILED: " : "SELFTEST PASSED") << (g_fail ? std::to_string(g_fail) : "") << "\n";
    return g_fail ? 1 : 0;
}

int cmd_bench_kernels(const Args& a) {
    const size_t mb = static_cast<size_t>(a.num("mb", 256));
    const int64_t cols = 4096;
    const int64_t rows = static_cast<int64_t>(mb * 1024 * 1024 / type_nbytes(GGMLType::Q4_0, cols));
    std::vector<uint8_t> buf(type_nbytes(GGMLType::Q4_0, cols) * static_cast<size_t>(rows));
    std::mt19937 rng(1);
    for (auto& b : buf) b = static_cast<uint8_t>(rng());
    for (int64_t r = 0; r < rows; ++r)  // keep scales finite/small
        for (int64_t b = 0; b < cols / QK; ++b)
            reinterpret_cast<BlockQ4_0*>(buf.data())[r * (cols / QK) + b].d = fp32_to_fp16(0.01f);
    TensorView w;
    w.name = "bench";
    w.type = GGMLType::Q4_0;
    w.shape = {rows, cols};
    w.data = buf.data();
    w.nbytes = buf.size();
    std::vector<float> x(static_cast<size_t>(cols), 0.5f), y(static_cast<size_t>(rows));
    kernels::matvec(w, x.data(), y.data());  // warm-up / page-in
    const int iters = static_cast<int>(a.num("iters", 10));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) kernels::matvec(w, x.data(), y.data());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gbs = static_cast<double>(buf.size()) * iters / s / 1e9;
    std::cout << std::fixed << std::setprecision(2) << "Q4_0 GEMV " << rows << "x" << cols << " (" << mib(buf.size())
              << " MiB weights), " << iters << " iters: " << s * 1000 / iters << " ms/iter, " << gbs
              << " GB/s effective weight bandwidth (measured on this host)\n";
    return 0;
}

int cmd_bench(const Args& a) {
    if (a.pos.empty()) throw std::runtime_error("bench: missing model path");
    GGUFFile f(a.pos[0]);
    Engine e(f, engine_options(a));
    const int n = static_cast<int>(a.num("n", 64));
    int tok = 1;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) tok = e.greedy_next(e.forward(tok));
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << std::fixed << std::setprecision(2) << n << " decode steps in " << s * 1000 << " ms -> " << n / s
              << " tok/s (measured, this host, this model file)\n";
    print_offload(std::cout, e);
    return 0;
}

int cmd_bench_cuda(const Args& a) {
    const CudaInfo& ci = cuda_info();
    if (!ci.available) {
        std::cout << "cuda unavailable: " << ci.reason << "\n";
        return 1;
    }
    const auto b = cuda_bench(static_cast<size_t>(a.num("mb", 256)));
    std::cout << std::fixed << std::setprecision(2) << "device: " << ci.device << " (sm_" << ci.cc_major << ci.cc_minor
              << ")\n"
              << "H2D pinned   : " << b.h2d_pinned_gbs << " GB/s\n"
              << "H2D pageable : " << b.h2d_pageable_gbs << " GB/s\n"
              << "Q4_0 GEMV    : " << b.gemv_q4_0_ms << " ms/iter, " << b.gemv_q4_0_gbs
              << " GB/s weight bandwidth\n(all values measured on this host at run time)\n";
    return 0;
}

void usage() {
    std::cout << "usage: prometheus-run <info|inspect|forward|generate|selftest|bench-kernels|bench> [args]\n"
                 "  inspect  model.gguf [--header-only [--summary-json]] [--vram-mb N] [--ctx N] [--all]\n"
                 "  forward  model.gguf --tokens 1,2,3 [--kv f32|q8_0] [--exact] [--expert-cache-mb N] [--json]\n"
                 "  generate model.gguf --tokens 1,2,3 --n 16\n"
                 "  selftest [--dir DIR]\n"
                 "  bench-kernels [--mb 256] [--iters 10]\n"
                 "  bench    model.gguf [--n 64] [--expert-cache-mb N] [--cuda-experts] [--admit always|second]\n"
                 "  bench-cuda [--mb 256]\n";
}

}  // namespace

int main(int argc, char** argv) {
    const Args a = parse(argc, argv);
    try {
        if (a.cmd == "info") return cmd_info();
        if (a.cmd == "inspect") return cmd_inspect(a);
        if (a.cmd == "forward") return cmd_forward(a, false);
        if (a.cmd == "generate") return cmd_forward(a, true);
        if (a.cmd == "selftest") return cmd_selftest(a);
        if (a.cmd == "bench-kernels") return cmd_bench_kernels(a);
        if (a.cmd == "bench") return cmd_bench(a);
        if (a.cmd == "bench-cuda") return cmd_bench_cuda(a);
        usage();
        return a.cmd.empty() || a.cmd == "help" || a.cmd == "--help" ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
