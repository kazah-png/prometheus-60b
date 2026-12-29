// Unit tests for the C++ runtime (no external framework; registered with CTest).
#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <locale>
#include <random>
#include <string>
#include <vector>

#include "cuda_backend.hpp"
#include "engine.hpp"
#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "moe_offload.hpp"
#include "tensor.hpp"

#if !defined(_WIN32)
#include <cerrno>
#include <csignal>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace prometheus;
namespace fs = std::filesystem;

static int g_failures = 0;
static int g_checks = 0;
#define CHECK(cond)                                                                  \
    do {                                                                             \
        ++g_checks;                                                                  \
        if (!(cond)) {                                                               \
            ++g_failures;                                                            \
            std::fprintf(stderr, "  CHECK FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                            \
    } while (0)

static std::vector<float> randn(size_t n, uint32_t seed, float scale = 1.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}

static void test_fp16() {
    // exhaustive: every finite half converts to float and back unchanged
    int bad = 0;
    for (uint32_t h = 0; h < 0x10000; ++h) {
        const uint16_t hh = static_cast<uint16_t>(h);
        if (((hh >> 10) & 0x1f) == 0x1f) continue;  // inf / nan
        if (fp32_to_fp16(fp16_to_fp32(hh)) != hh) ++bad;
    }
    CHECK(bad == 0);
    CHECK(fp32_to_fp16(1.0f) == 0x3c00);
    CHECK(fp32_to_fp16(-2.0f) == 0xc000);
    CHECK(fp32_to_fp16(1e10f) == 0x7c00);  // overflow -> inf
    CHECK(fp16_to_fp32(0x0001) > 0.0f);    // smallest subnormal survives
}

static void test_quant_roundtrip() {
    auto x = randn(1024, 1);
    std::vector<BlockQ8_0> q8(32);
    std::vector<BlockQ4_0> q4(32);
    std::vector<float> y(1024);
    kernels::quantize_row_q8_0(x.data(), q8.data(), 1024);
    kernels::dequantize_row(GGMLType::Q8_0, reinterpret_cast<uint8_t*>(q8.data()), y.data(), 1024);
    double e8 = 0, s = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        e8 += (x[i] - y[i]) * (x[i] - y[i]);
        s += x[i] * x[i];
    }
    kernels::quantize_row_q4_0(x.data(), q4.data(), 1024);
    kernels::dequantize_row(GGMLType::Q4_0, reinterpret_cast<uint8_t*>(q4.data()), y.data(), 1024);
    double e4 = 0;
    for (size_t i = 0; i < x.size(); ++i) e4 += (x[i] - y[i]) * (x[i] - y[i]);
    const double sqnr8 = 10 * std::log10(s / e8), sqnr4 = 10 * std::log10(s / e4);
    std::printf("  sqnr q8_0=%.1f dB q4_0=%.1f dB\n", sqnr8, sqnr4);
    CHECK(sqnr8 > 38.0);
    CHECK(sqnr4 > 17.0);
    CHECK(type_nbytes(GGMLType::Q4_0, 64) == 36);
    CHECK(type_nbytes(GGMLType::Q8_0, 64) == 68);
}

static void test_simd_matches_scalar() {
    for (uint32_t seed = 0; seed < 20; ++seed) {
        const int64_t n = 32 * (1 + seed % 9);
        auto a = randn(static_cast<size_t>(n), seed), b = randn(static_cast<size_t>(n), seed + 100);
        std::vector<BlockQ8_0> qa(static_cast<size_t>(n / 32)), qb(static_cast<size_t>(n / 32));
        std::vector<BlockQ4_0> q4(static_cast<size_t>(n / 32));
        kernels::quantize_row_q8_0(a.data(), qa.data(), n);
        kernels::quantize_row_q8_0(b.data(), qb.data(), n);
        kernels::quantize_row_q4_0(a.data(), q4.data(), n);
        const float s8 = kernels::dot_q8_0_q8_0(qa.data(), qb.data(), n);
        const float r8 = kernels::dot_q8_0_q8_0_scalar(qa.data(), qb.data(), n);
        const float s4 = kernels::dot_q4_0_q8_0(q4.data(), qb.data(), n);
        const float r4 = kernels::dot_q4_0_q8_0_scalar(q4.data(), qb.data(), n);
        const float sf = kernels::dot_f32(a.data(), b.data(), n);
        const float rf = kernels::dot_f32_scalar(a.data(), b.data(), n);
        CHECK(std::fabs(s8 - r8) <= 1e-4f * (1 + std::fabs(r8)));
        CHECK(std::fabs(s4 - r4) <= 1e-4f * (1 + std::fabs(r4)));
        CHECK(std::fabs(sf - rf) <= 1e-4f * (1 + std::fabs(rf)));
    }
}

static void test_matvec_threads_and_types() {
    const int64_t rows = 300, cols = 1024;
    auto w = randn(static_cast<size_t>(rows * cols), 3, 0.05f);
    auto x = randn(static_cast<size_t>(cols), 4);
    std::vector<float> ref(static_cast<size_t>(rows));
    for (int64_t r = 0; r < rows; ++r) ref[static_cast<size_t>(r)] = kernels::dot_f32_scalar(&w[static_cast<size_t>(r * cols)], x.data(), cols);
    for (GGMLType t : {GGMLType::F32, GGMLType::F16, GGMLType::Q8_0, GGMLType::Q4_0}) {
        std::vector<uint8_t> buf(type_nbytes(t, rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            uint8_t* dst = buf.data() + r * type_nbytes(t, cols);
            const float* src = &w[static_cast<size_t>(r * cols)];
            if (t == GGMLType::F32) std::memcpy(dst, src, cols * 4);
            if (t == GGMLType::F16)
                for (int64_t i = 0; i < cols; ++i) reinterpret_cast<uint16_t*>(dst)[i] = fp32_to_fp16(src[i]);
            if (t == GGMLType::Q8_0) kernels::quantize_row_q8_0(src, reinterpret_cast<BlockQ8_0*>(dst), cols);
            if (t == GGMLType::Q4_0) kernels::quantize_row_q4_0(src, reinterpret_cast<BlockQ4_0*>(dst), cols);
        }
        TensorView v{"w", t, {rows, cols}, buf.data(), buf.size()};
        std::vector<float> y1(static_cast<size_t>(rows)), y8(static_cast<size_t>(rows));
        kernels::matvec(v, x.data(), y1.data(), false, 1);
        kernels::matvec(v, x.data(), y8.data(), true, 8);
        double err = 0, mag = 0;
        for (int64_t r = 0; r < rows; ++r) {
            err = std::max(err, static_cast<double>(std::fabs(y8[static_cast<size_t>(r)] - ref[static_cast<size_t>(r)])));
            mag = std::max(mag, static_cast<double>(std::fabs(ref[static_cast<size_t>(r)])));
        }
        const double tol = t == GGMLType::Q4_0 ? 0.25 : (t == GGMLType::Q8_0 ? 0.03 : 1e-3);
        std::printf("  matvec %-5s rel max err %.4f\n", type_name(t), err / mag);
        CHECK(err / mag < tol);
        if (!is_quantized(t)) CHECK(y1 == y8);
    }
}

// Thousands of back-to-back parallel regions: catches lost wake-ups, double
// execution of a task index, and stragglers leaking into the next region.
static void test_thread_pool_stress() {
    const int64_t rows = 256, cols = 512;  // 131k MACs -> takes the parallel path
    auto w = randn(static_cast<size_t>(rows * cols), 31, 0.05f);
    TensorView v{"w", GGMLType::F32, {rows, cols}, reinterpret_cast<const uint8_t*>(w.data()), w.size() * 4};
    std::vector<float> ref(static_cast<size_t>(rows)), y(static_cast<size_t>(rows));
    int mismatches = 0;
    for (int it = 0; it < 4000; ++it) {
        auto x = randn(static_cast<size_t>(cols), 1000 + static_cast<uint32_t>(it % 7));
        kernels::matvec(v, x.data(), ref.data(), false, 1);
        std::fill(y.begin(), y.end(), -12345.0f);
        kernels::matvec(v, x.data(), y.data(), false, 0);
        if (y != ref) ++mismatches;
    }
    CHECK(mismatches == 0);
}

static void test_rope() {
    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i) inv[static_cast<size_t>(i)] = 1.0f / std::pow(10000.0f, 2.0f * i / 32.0f);
    auto q = randn(32, 5), k = randn(32, 6);
    // <R(p)q, R(p+d)k> independent of p
    auto score = [&](int p) {
        auto qq = q, kk = k;
        kernels::rope_inplace(qq.data(), 32, p, inv.data(), 1.0f);
        kernels::rope_inplace(kk.data(), 32, p + 7, inv.data(), 1.0f);
        return kernels::dot_f32_scalar(qq.data(), kk.data(), 32);
    };
    CHECK(std::fabs(score(0) - score(100)) < 1e-3f);
    CHECK(std::fabs(score(3) - score(1000)) < 1e-2f);
}

static void test_kv_cache() {
    for (KVPrecision prec : {KVPrecision::F32, KVPrecision::Q8_0}) {
        KVCacheConfig c;
        c.n_layers = 2;
        c.n_kv_heads = 2;
        c.head_dim = 32;
        c.page_size = 4;
        c.max_tokens = 64;
        c.precision = prec;
        PagedKVCache kv(c);
        const int T = 11, H = 4, kvd = 64;
        std::vector<std::vector<float>> ks, vs;
        for (int t = 0; t < T; ++t) {
            ks.push_back(randn(kvd, 10 + t));
            vs.push_back(randn(kvd, 50 + t));
            for (int l = 0; l < 2; ++l) kv.append(l, ks.back().data(), vs.back().data());
        }
        CHECK(kv.length() == T);
        CHECK(kv.pages_in_use() == 3);
        auto q = randn(static_cast<size_t>(H * 32), 99);
        std::vector<float> out(static_cast<size_t>(H * 32));
        kv.attention(1, q.data(), out.data(), H, 0.2f);
        // naive reference
        double maxerr = 0;
        for (int h = 0; h < H; ++h) {
            const int kvh = h / 2;
            std::vector<double> sc(T);
            double m = -1e30;
            for (int t = 0; t < T; ++t) {
                double s = 0;
                for (int i = 0; i < 32; ++i) s += q[static_cast<size_t>(h * 32 + i)] * ks[static_cast<size_t>(t)][static_cast<size_t>(kvh * 32 + i)];
                sc[static_cast<size_t>(t)] = s * 0.2;
                m = std::max(m, sc[static_cast<size_t>(t)]);
            }
            double z = 0;
            for (auto& s : sc) z += (s = std::exp(s - m));
            for (int i = 0; i < 32; ++i) {
                double o = 0;
                for (int t = 0; t < T; ++t) o += sc[static_cast<size_t>(t)] / z * vs[static_cast<size_t>(t)][static_cast<size_t>(kvh * 32 + i)];
                maxerr = std::max(maxerr, std::fabs(o - out[static_cast<size_t>(h * 32 + i)]));
            }
        }
        std::printf("  kv %-4s attention max err %.2e, %zu B/token\n", kv_precision_name(prec), maxerr, kv.bytes_per_token());
        CHECK(maxerr < (prec == KVPrecision::F32 ? 1e-4 : 5e-2));
        kv.truncate(5);
        CHECK(kv.length() == 5);
        CHECK(kv.pages_in_use() == 2);
        CHECK(kv.pages_free() == 14);
        bool threw = false;
        try {
            for (int i = 0; i < 100; ++i) kv.append(0, ks[0].data(), vs[0].data());
        } catch (const std::exception&) {
            threw = true;
        }
        CHECK(threw);
    }
    // Q8_0 row footprint for the 60B config: 8 kv heads x 128 = 1024 values -> 1088 B
    KVCacheConfig big;
    big.n_layers = 48;
    big.n_kv_heads = 8;
    big.head_dim = 128;
    big.max_tokens = 16;
    PagedKVCache kv60(big);
    CHECK(kv60.bytes_per_token() == 104448);
}

static void test_lru_cache() {
    std::vector<uint8_t> blob(4096);
    for (size_t i = 0; i < blob.size(); ++i) blob[i] = static_cast<uint8_t>(i * 31);
    auto mk = [&](int e) {
        TensorView t{"x", GGMLType::F32, {4, 8}, blob.data() + e * 384, 128};
        return ExpertSlices{t, t, t};  // 384 bytes per expert
    };
    ExpertCache cache(384 * 3, nullptr);
    cache.acquire(0, 0, mk(0));
    cache.acquire(0, 1, mk(1));
    cache.acquire(0, 2, mk(2));
    CHECK(cache.resident() == 3);
    cache.acquire(0, 0, mk(0));  // hit: 0 becomes MRU
    cache.acquire(0, 3, mk(3));  // evicts LRU = 1
    CHECK(cache.contains(0, 0));
    CHECK(!cache.contains(0, 1));
    CHECK(cache.contains(0, 3));
    CHECK(cache.stats().hits == 1);
    CHECK(cache.stats().misses == 4);
    CHECK(cache.stats().evictions == 1);
    CHECK(cache.used_bytes() <= cache.budget());
    auto v = cache.acquire(0, 3, mk(3));
    CHECK(std::memcmp(v.gate.data, blob.data() + 3 * 384, 128) == 0);  // content copied faithfully
    CHECK(v.gate.data != blob.data() + 3 * 384);                        // ...into the cache arena
    ExpertCache tiny(100, nullptr);
    auto b = tiny.acquire(0, 0, mk(0));
    CHECK(tiny.stats().bypasses == 1);
    CHECK(b.gate.data == mk(0).gate.data);

    // Second-touch admission: first miss is served from host, second admits.
    ExpertCache st(384 * 2, nullptr, Admission::SecondTouch, /*ghost_capacity=*/2);
    auto s1 = st.acquire(0, 0, mk(0));
    CHECK(s1.gate.data == mk(0).gate.data);  // host pointer: run on the CPU
    CHECK(st.resident() == 0 && st.stats().deferred == 1 && st.stats().bytes_uploaded == 0);
    auto s2 = st.acquire(0, 0, mk(0));
    CHECK(s2.gate.data != mk(0).gate.data);  // admitted into the arena
    CHECK(std::memcmp(s2.gate.data, mk(0).gate.data, 128) == 0);
    CHECK(st.resident() == 1 && st.stats().bytes_uploaded == 384);
    st.acquire(0, 0, mk(0));
    CHECK(st.stats().hits == 1 && st.stats().misses == 2);
    // One-off experts never displace the resident one ...
    for (int e = 1; e <= 6; ++e) st.acquire(1, e, mk(e % 8));
    CHECK(st.contains(0, 0) && st.resident() == 1 && st.stats().evictions == 0);
    // ... and the bounded ghost list forgets old first touches (capacity 2).
    CHECK(st.ghost_size() == 2);
    st.acquire(1, 1, mk(1));  // key (1,1) was pushed out of the ghost list -> deferred again
    CHECK(!st.contains(1, 1));
    st.acquire(1, 6, mk(6));  // (1,6) is still remembered -> admitted
    CHECK(st.contains(1, 6));
}

// A small header fixture independent of the model writer, with optional
// padding and a caller-chosen data extent. No model or inference is needed.
static void write_tensor_fixture(const fs::path& path, const std::vector<uint64_t>& dims,
                                 GGMLType type, uint64_t offset, size_t payload,
                                 uint32_t alignment = 32, bool pad_header = true) {
    std::ofstream out(path, std::ios::binary);
    auto put = [&](auto value) {
        out.write(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    auto str = [&](const std::string& value) {
        put(static_cast<uint64_t>(value.size()));
        out.write(value.data(), static_cast<std::streamsize>(value.size()));
    };
    out.write("GGUF", 4);
    put(uint32_t{3});
    put(uint64_t{1});
    put(uint64_t{1});
    str("general.alignment");
    put(static_cast<uint32_t>(GGUFValueType::UINT32));
    put(alignment);
    str("example");
    put(static_cast<uint32_t>(dims.size()));
    for (auto dim : dims) put(dim); // ggml dimension order
    put(static_cast<uint32_t>(type));
    put(offset);
    if (pad_header) {
        const auto pos = static_cast<size_t>(out.tellp());
        for (size_t i = 0; i < (alignment - pos % alignment) % alignment; ++i) out.put(0);
    }
    for (size_t i = 0; i < payload; ++i) out.put(0);
    if (!out) throw std::runtime_error("cannot write tensor fixture");
}

static void test_gguf_tensor_extents(const fs::path& dir) {
    const auto path = dir / "extent.gguf";
    auto rejects = [&](const std::vector<uint64_t>& dims, GGMLType type,
                       uint64_t offset, size_t payload, uint32_t alignment = 32,
                       bool pad_header = true) {
        write_tensor_fixture(path, dims, type, offset, payload, alignment, pad_header);
        bool threw = false;
        try {
            GGUFFile f(path.string());
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
    };
    // A valid record ending exactly at EOF, after an aligned gap.
    write_tensor_fixture(path, {4, 2}, GGMLType::F32, 32, 64);
    {
        GGUFFile f(path.string());
        CHECK(f.tensor("example").shape == std::vector<int64_t>({2, 4}));
        CHECK(f.tensor("example").nbytes == 32);
        CHECK(f.data_offset() + 64 == f.file_size());
    }
    write_tensor_fixture(path, {32, 2}, GGMLType::Q4_0, 0, 36);
    {
        GGUFFile f(path.string());
        CHECK(f.tensor("example").nbytes == 36);
        CHECK(f.tensor("example").row_bytes() == 18);
    }
    rejects({4, 2}, GGMLType::F32, 32, 63); // one byte short
    rejects({4}, GGMLType::F32, 1, 32); // misaligned
    rejects({0}, GGMLType::F32, 0, 32);
    rejects({16, 2}, GGMLType::Q4_0, 0, 32); // total fits one block, rows do not
    rejects({4}, GGMLType::F32, 64, 32); // offset beyond end
    rejects({4}, GGMLType::F32, 0, 0, 4096, false); // missing padding
    // Dimensions and sizes must be representable before multiplying;
    // a tiny file cannot claim an extent larger than its mapping.
    const auto max = std::numeric_limits<uint64_t>::max();
    rejects({max}, GGMLType::F32, 0, 32);
    rejects({uint64_t{1} << 62, 4}, GGMLType::F32, 0, 32);
    rejects({uint64_t{1} << 62}, GGMLType::F32, 0, 32);
    rejects({4}, GGMLType::F32, max - 31, 32);
}

// Independent GGUF v3 header only: no trained weights or inference.
// Write scalar fields in little-endian order rather than sharing the loader.
class HeaderFixture {
public:
    HeaderFixture(uint64_t tensors, uint64_t metadata) {
        bytes_ = {'G', 'G', 'U', 'F'};
        put(3, 4);
        put(tensors, 8);
        put(metadata, 8);
    }

    void put(uint64_t value, size_t width) {
        for (size_t i = 0; i < width; ++i) bytes_.push_back(static_cast<uint8_t>(value >> (8 * i)));
    }
    void str(const std::string& value) {
        put(value.size(), 8);
        bytes_.insert(bytes_.end(), value.begin(), value.end());
    }
    void metadata(const std::string& key, GGUFValueType type) {
        str(key);
        put(static_cast<uint32_t>(type), 4);
    }
    void array(GGUFValueType type, uint64_t count) {
        put(static_cast<uint32_t>(type), 4);
        put(count, 8);
    }
    void tensor(const std::string& name, uint64_t offset) {
        tensor(name, offset, GGMLType::F32, {1});
    }
    void tensor(const std::string& name, uint64_t offset, GGMLType type,
                const std::vector<uint64_t>& dims) {
        str(name);
        put(dims.size(), 4);
        for (auto dim : dims) put(dim, 8); // ggml dimension order
        put(static_cast<uint32_t>(type), 4);
        put(offset, 8);
    }
    void write(const fs::path& path, size_t alignment = 32, size_t payload = 0,
               bool patterned = false) {
        while (bytes_.size() % alignment) bytes_.push_back(0);
        const size_t start = bytes_.size();
        bytes_.resize(start + payload);
        if (patterned) {
            for (size_t i = 0; i < payload; ++i)
                bytes_[start + i] = static_cast<uint8_t>(i * 73 + i / 251 + 19);
        }
        std::ofstream out(path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes_.data()), static_cast<std::streamsize>(bytes_.size()));
        if (!out) throw std::runtime_error("cannot write header fixture");
    }

private:
    std::vector<uint8_t> bytes_;
};

static void test_mapped_input(const fs::path& dir) {
    const auto root = dir / "mapped_input_validation";
    fs::create_directories(root);
    auto rejects = [](const std::string& path, const std::string& reason) {
        std::string error;
        try {
            MappedFile file(path);
        } catch (const std::runtime_error& ex) {
            error = ex.what();
        }
        CHECK(!error.empty());
        if (!reason.empty()) CHECK(error.find(reason) != std::string::npos);
    };

    for (size_t size : {size_t{1}, size_t{2}, size_t{7}, size_t{8}, size_t{31},
                        size_t{32}, size_t{63}, size_t{64}, size_t{127}, size_t{255},
                        size_t{4095}, size_t{4096}, size_t{4097}, size_t{8193}}) {
        const auto path = root / ("file_" + std::to_string(size));
        std::vector<uint8_t> expected(size);
        for (size_t i = 0; i < size; ++i)
            expected[i] = static_cast<uint8_t>(i * 43 + size);
        {
            std::ofstream out(path, std::ios::binary);
            out.write(reinterpret_cast<const char*>(expected.data()),
                      static_cast<std::streamsize>(expected.size()));
            if (!out) throw std::runtime_error("cannot write mapping fixture");
        }
        {
            MappedFile first(path.string());
            MappedFile second(path.string());
            CHECK(first.path() == path.string());
            CHECK(first.size() == size);
            CHECK(second.size() == size);
            CHECK(std::equal(expected.begin(), expected.end(), first.data()));
            CHECK(std::equal(expected.begin(), expected.end(), second.data()));
            // The prefix names a real file. An embedded NUL must not
            // silently open that prefix through the C path API.
            for (const std::string suffix : {"", ".other", "/another"}) {
                rejects(path.string() + '\0' + suffix, "NUL in GGUF file path");
            }
        }
        CHECK(fs::remove(path));
    }
    const auto empty = root / "empty";
    { std::ofstream out(empty, std::ios::binary); }
    rejects(empty.string(), "empty file");
    rejects((root / "missing").string(), "");
    rejects(root.string(), "");
    rejects(std::string(), "");
    CHECK(fs::remove(empty));

    const auto valid_header = root / "valid.gguf";
    HeaderFixture(0, 0).write(valid_header);
    {
        GGUFFile valid(valid_header.string());
        CHECK(valid.version() == 3);
    }
    bool rejected_path = false;
    try {
        GGUFFile invalid(valid_header.string() + '\0' + ".other");
    } catch (const std::runtime_error& ex) {
        rejected_path = std::string(ex.what()).find("NUL in GGUF file path") != std::string::npos;
    }
    CHECK(rejected_path);
    CHECK(fs::remove(valid_header));

#if !defined(_WIN32)
    // An unopened FIFO previously blocked at open(O_RDONLY), before
    // fstat could reject its type. Keep the regression bounded even on
    // a broken implementation: only the child is given a short alarm.
    const std::string fifo = (root / "fixture.fifo").string();
    if (::mkfifo(fifo.c_str(), 0600) != 0)
        throw std::runtime_error("cannot create FIFO fixture");
    const pid_t child = ::fork();
    if (child == 0) {
        std::signal(SIGALRM, SIG_DFL);
        ::alarm(3);
        try {
            MappedFile file(fifo);
            ::_exit(1);
        } catch (const std::runtime_error& ex) {
            ::_exit(std::string(ex.what()).find("not a regular file") != std::string::npos ? 0 : 2);
        } catch (...) {
            ::_exit(3);
        }
    }
    int status = 0;
    pid_t waited = -1;
    if (child > 0) {
        do { waited = ::waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    }
    CHECK(child > 0 && waited == child);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(fs::remove(fifo));
#endif
    CHECK(fs::remove(root));
}

static void test_gguf_diagnostic_text(const fs::path& dir) {
    using T = GGUFValueType;
    std::string all_bytes;
    std::string expected = "\"";
    for (unsigned i = 0; i < 256; ++i) {
        const std::string byte(1, static_cast<char>(i));
        all_bytes += byte;
        std::string escaped;
        if (i == '"' || i == '\\') {
            escaped = std::string("\\") + byte;
        } else if (i >= 32 && i < 127) {
            escaped = byte;
        } else {
            char buffer[5];
            std::snprintf(buffer, sizeof(buffer), "\\x%02X", i);
            escaped = buffer;
        }
        CHECK(quote_gguf_text(byte) == "\"" + escaped + "\"");
        expected += escaped;
    }
    expected += '"';
    CHECK(quote_gguf_text("") == "\"\"");
    CHECK(quote_gguf_text(all_bytes) == expected);
    CHECK(std::all_of(expected.begin(), expected.end(),
                      [](unsigned char ch) { return ch >= 32 && ch < 127; }));

    const auto path = dir / "diagnostic_text.gguf";
    const std::string tensor_name = "fixture.\n\x1b[0m\xc3\xa9";
    HeaderFixture h(1, 2);
    h.metadata("fixture.bytes", T::STRING);
    h.str(all_bytes);
    h.metadata("fixture.nested", T::ARRAY);
    h.array(T::ARRAY, 2);
    h.array(T::STRING, 2);
    h.str(all_bytes);
    h.str("\\x41");
    h.array(T::BOOL, 1);
    h.put(1, 1);
    h.tensor(tensor_name, 0);
    h.write(path, 32, 4);
    GGUFFile f(path.string());
    CHECK(f.get("fixture.bytes").as_str() == all_bytes);
    CHECK(f.get("fixture.bytes").to_string() == expected);
    const auto& nested = f.get("fixture.nested");
    CHECK(nested.as_array()[0].as_array()[0].as_str() == all_bytes);
    CHECK(nested.as_array()[0].as_array()[1].as_str() == "\\x41");
    CHECK(nested.to_string() == "[[" + expected + ", \"\\\\x41\"], [true]]");
    CHECK(nested.to_string(1) == "[[" + expected + ", ... (2 items)], ... (2 items)]");
    CHECK(nested.to_string(0) == "[... (2 items)]");
    CHECK(f.tensor_order() == std::vector<std::string>{tensor_name});
    CHECK(f.tensor(tensor_name).name == tensor_name);
    CHECK(quote_gguf_text(tensor_name) == "\"fixture.\\x0A\\x1B[0m\\xC3\\xA9\"");

    // Distinct plain input and escape-looking input stay distinguishable.
    for (unsigned i = 0; i < 256; ++i) {
        char buffer[5];
        std::snprintf(buffer, sizeof(buffer), "\\x%02X", i);
        CHECK(quote_gguf_text(std::string(1, static_cast<char>(i))) != quote_gguf_text(buffer));
    }
}

static void test_gguf_diagnostic_numbers(const fs::path& dir) {
    using T = GGUFValueType;
    // Deliberately make the global locale unsuitable for a portable
    // diagnostic: comma decimal point, grouping every three digits.
    class GroupedNumbers : public std::numpunct<char> {
        char do_decimal_point() const override { return ','; }
        char do_thousands_sep() const override { return '_'; }
        std::string do_grouping() const override { return "\3"; }
    };
    struct LocaleGuard {
        std::locale prior = std::locale();
        ~LocaleGuard() { std::locale::global(prior); }
    } guard;
    std::locale::global(std::locale(std::locale::classic(), new GroupedNumbers));
    GGUFValue number;
    auto check_roundtrip = [&](double value, T type) {
        number.type = type;
        number.v = value;
        const std::string text = number.to_string();
        if (std::isnan(value)) {
            CHECK(text == "nan");
        } else if (std::isinf(value)) {
            CHECK(text == (std::signbit(value) ? "-inf" : "inf"));
        } else {
            double recovered = 0;
            const auto outcome = std::from_chars(text.data(), text.data() + text.size(),
                                                 recovered, std::chars_format::general);
            CHECK(outcome.ec == std::errc{} && outcome.ptr == text.data() + text.size());
            CHECK(std::bit_cast<uint64_t>(recovered) == std::bit_cast<uint64_t>(value));
            CHECK(text.find_first_of(",_") == std::string::npos);
            CHECK(std::bit_cast<uint64_t>(number.as_f64()) == std::bit_cast<uint64_t>(value));
        }
    };
    for (double value : {0.0, -0.0, 1.0, std::nextafter(1.0, 2.0),
                         std::nextafter(1.0, 0.0), -1234567.123456789,
                         std::numeric_limits<double>::denorm_min(),
                         -std::numeric_limits<double>::denorm_min(),
                         std::numeric_limits<double>::min(),
                         std::numeric_limits<double>::max(),
                         -std::numeric_limits<double>::max(),
                         std::numeric_limits<double>::infinity(),
                         -std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
        check_roundtrip(value, T::FLOAT64);
    std::mt19937_64 rng(0x1515);
    for (size_t i = 0; i < 4096; ++i) {
        check_roundtrip(std::bit_cast<double>(rng()), T::FLOAT64);
        check_roundtrip(static_cast<double>(std::bit_cast<float>(static_cast<uint32_t>(rng()))),
                        T::FLOAT32);
    }

    number.type = T::UINT64;
    number.v = std::numeric_limits<uint64_t>::max();
    CHECK(number.to_string() == "18446744073709551615");
    number.type = T::INT64;
    number.v = std::numeric_limits<int64_t>::min();
    CHECK(number.to_string() == "-9223372036854775808");
    number.type = T::FLOAT64;
    number.v = 1.0;
    const auto one = number.to_string();
    number.v = std::nextafter(1.0, 2.0);
    CHECK(number.to_string() != one);

    // Independent inert serialized numeric array. Rendering must retain
    // all stored values and not turn grouping into extra separators.
    HeaderFixture h(0, 1);
    h.metadata("fixture.numbers", T::ARRAY);
    h.array(T::FLOAT64, 5);
    for (double value : {1.0, std::nextafter(1.0, 2.0), -0.0,
                         std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()})
        h.put(std::bit_cast<uint64_t>(value), 8);
    const auto path = dir / "diagnostic_numbers.gguf";
    h.write(path);
    GGUFFile file(path.string());
    const auto& array = file.get("fixture.numbers");
    CHECK(array.to_string() == "[1, 1.0000000000000002, -0, inf, nan]");
    CHECK(std::bit_cast<uint64_t>(array.as_array()[1].as_f64()) == 0x3ff0000000000001ULL);
    CHECK(std::bit_cast<uint64_t>(array.as_array()[2].as_f64()) == 0x8000000000000000ULL);
}

static void test_gguf_diagnostic_array_limits(const fs::path& dir) {
    using T = GGUFValueType;
    // Each serialized outer array contains arrays of independently
    // generated integer sequences, including empty and long children.
    HeaderFixture h(0, 1);
    h.metadata("fixture.arrays", T::ARRAY);
    constexpr size_t outer = 13;
    h.array(T::ARRAY, outer);
    std::vector<std::vector<uint64_t>> ledger;
    for (size_t i = 0; i < outer; ++i) {
        const size_t count = (i * 11) % 17;
        h.array(T::UINT64, count);
        ledger.emplace_back();
        for (size_t j = 0; j < count; ++j) {
            uint64_t value = uint64_t(i) * 100 + j;
            ledger.back().push_back(value);
            h.put(value, 8);
        }
    }
    const auto path = dir / "diagnostic_array_limits.gguf";
    h.write(path);
    GGUFFile file(path.string());
    const auto& array = file.get("fixture.arrays");
    auto reference = [&](size_t limit) {
        std::vector<std::string> rows;
        auto join = [](const std::vector<std::string>& parts) {
            std::string result = "[";
            for (const auto& item : parts) {
                if (result.size() != 1) result += ", ";
                result += item;
            }
            return result + "]";
        };
        auto marker = [](size_t count) {
            return "... (" + std::to_string(count) + " items)";
        };
        for (size_t i = 0; i < outer && i < limit; ++i) {
            std::vector<std::string> fields;
            for (size_t j = 0; j < ledger[i].size() && j < limit; ++j)
                fields.push_back(std::to_string(ledger[i][j]));
            if (ledger[i].size() > limit) fields.push_back(marker(ledger[i].size()));
            rows.push_back(join(fields));
        }
        if (outer > limit) rows.push_back(marker(outer));
        return join(rows);
    };
    for (size_t limit = 0; limit <= 20; ++limit)
        CHECK(array.to_string(limit) == reference(limit));
    CHECK(array.to_string() == reference(8));
    CHECK(array.to_string(std::numeric_limits<size_t>::max()) == reference(20));
    CHECK(array.as_array().size() == outer);
    for (size_t i = 0; i < outer; ++i) {
        const auto& values = array.as_array()[i].as_array();
        CHECK(values.size() == ledger[i].size());
        for (size_t j = 0; j < values.size(); ++j)
            CHECK(values[j].as_u64() == ledger[i][j]);
    }
    // A caller-built third level, with zero and one limits, demonstrates
    // that the selected bound reaches grandchildren rather than reverting
    // to the default. Scalar rendering is independent of the array limit.
    GGUFValue wrapper;
    wrapper.type = T::ARRAY;
    wrapper.v = std::vector<GGUFValue>{array, array};
    CHECK(wrapper.to_string(0) == "[... (2 items)]");
    CHECK(wrapper.to_string(1) == "[" + reference(1) + ", ... (2 items)]");
    CHECK(wrapper.to_string(20) == "[" + reference(20) + ", " + reference(20) + "]");
    CHECK(array.as_array()[0].to_string(0) == "[]");
    CHECK(array.as_array()[1].as_array()[0].to_string(0) == "100");
}

static void test_gguf_header_records(const fs::path& dir) {
    using T = GGUFValueType;
    const auto path = dir / "header_records.gguf";
    auto rejects = [&](HeaderFixture fixture, const std::string& reason, size_t payload = 0) {
        fixture.write(path, 32, payload);
        std::string error;
        try {
            GGUFFile f(path.string());
        } catch (const std::runtime_error& ex) {
            error = ex.what();
        }
        CHECK(error.find(reason) != std::string::npos);
    };

    // Valid typed arrays, including empty and nested arrays, preserve the
    // distinction between a NUL in a string value and one in an identifier.
    {
        HeaderFixture h(2, 5);
        h.metadata("general.alignment", T::UINT32);
        h.put(64, 4);
        h.metadata("example.enabled", T::BOOL);
        h.put(1, 1);
        h.metadata("example.empty", T::ARRAY);
        h.array(T::UINT16, 0);
        h.metadata("example.words", T::ARRAY);
        h.array(T::STRING, 2);
        h.str("");
        h.str(std::string("a\0b", 3));
        h.metadata("example.nested", T::ARRAY);
        h.array(T::ARRAY, 2);
        h.array(T::BOOL, 2);
        h.put(0, 1);
        h.put(1, 1);
        h.array(T::UINT64, 1);
        h.put(0x0123456789abcdefull, 8);
        h.tensor("second", 64);
        h.tensor("first", 0);
        h.write(path, 64, 68);
        GGUFFile f(path.string());
        CHECK(f.alignment() == 64 && f.metadata().size() == 5);
        CHECK(f.get("example.enabled").as_u64() == 1);
        CHECK(f.get("example.empty").as_array().empty());
        const auto& words = f.get("example.words").as_array();
        CHECK(words.size() == 2 && words[0].as_str().empty());
        CHECK(words[1].as_str() == std::string("a\0b", 3));
        const auto& nested = f.get("example.nested").as_array();
        CHECK(nested[0].as_array()[0].as_u64() == 0);
        CHECK(nested[0].as_array()[1].as_u64() == 1);
        CHECK(nested[1].as_array()[0].as_u64() == 0x0123456789abcdefull);
        CHECK(f.tensor_order() == std::vector<std::string>({"second", "first"}));
        CHECK(f.tensor("second").data - f.tensor("first").data == 64);
        CHECK(f.bytes_by_type().at("F32") == 8);
    }

    {
        HeaderFixture h(0, 2);
        h.metadata("example.value", T::UINT32);
        h.put(1, 4);
        h.metadata("example.value", T::UINT32);
        h.put(2, 4);
        rejects(h, "duplicate metadata key");
    }
    {
        HeaderFixture h(0, 1);
        h.metadata(std::string("example\0key", 11), T::UINT8);
        h.put(0, 1);
        rejects(h, "NUL in metadata key");
    }
    {
        HeaderFixture h(2, 0);
        h.tensor("same", 0);
        h.tensor("same", 32);
        rejects(h, "duplicate tensor name", 36);
    }
    {
        HeaderFixture h(1, 0);
        h.tensor(std::string("a\0b", 3), 0);
        rejects(h, "NUL in tensor name", 4);
    }
    for (auto type : {T::UINT64, T::INT32, T::UINT16}) {
        HeaderFixture h(0, 1);
        h.metadata("general.alignment", type);
        h.put(32, type == T::UINT64 ? 8 : type == T::INT32 ? 4 : 2);
        rejects(h, "alignment must be UINT32");
    }
    for (uint8_t v : {2, 255}) {
        HeaderFixture h(0, 1);
        h.metadata("example.bool", T::BOOL);
        h.put(v, 1);
        rejects(h, "invalid GGUF bool");
        HeaderFixture a(0, 1);
        a.metadata("example.bools", T::ARRAY);
        a.array(T::BOOL, 2);
        a.put(1, 1);
        a.put(v, 1);
        rejects(a, "invalid GGUF bool");
    }
    {
        HeaderFixture h(0, 1);
        h.metadata("example.empty", T::ARRAY);
        h.array(static_cast<T>(99), 0);
        rejects(h, "unknown GGUF value type");
    }
    // Even the minimum encoded item sizes must fit before reserving
    // the vector. A small fixture claims more items than it contains.
    for (auto type : {T::UINT8, T::UINT16, T::UINT32, T::FLOAT64, T::STRING, T::ARRAY}) {
        HeaderFixture h(0, 1);
        h.metadata("example.items", T::ARRAY);
        h.array(type, 256);
        rejects(h, "GGUF array exceeds remaining bytes");
    }
}

static void test_gguf_identifier_bounds(const fs::path& dir) {
    using T = GGUFValueType;
    const auto path = dir / "identifier_bounds.gguf";
    auto rejects = [&](HeaderFixture fixture, const std::string& reason, size_t payload = 0) {
        fixture.write(path, 32, payload);
        std::string error;
        try {
            GGUFFile f(path.string());
        } catch (const std::runtime_error& ex) {
            error = ex.what();
        }
        CHECK(error.find(reason) != std::string::npos);
    };

    // The string limits are measured in encoded bytes, not characters.
    // Numeric path components occur in standard keys such as base_model.0.name.
    const std::string max_key(65535, 'a');
    std::string max_name;
    for (int i = 0; i < 32; ++i) max_name += "\xc3\xa9";
    {
        HeaderFixture h(2, 3);
        h.metadata(max_key, T::UINT8);
        h.put(42, 1);
        h.metadata("general.base_model.0.name", T::STRING);
        h.str(std::string("Example\0Name", 12));
        h.metadata("example.word_2", T::UINT16);
        h.put(65535, 2);
        h.tensor(max_name, 32);
        h.tensor(std::string(64, 'x'), 0);
        h.write(path, 32, 36);
        GGUFFile f(path.string());
        CHECK(f.get(max_key).as_u64() == 42);
        CHECK(f.get("general.base_model.0.name").as_str() == std::string("Example\0Name", 12));
        CHECK(f.get("example.word_2").as_u64() == 65535);
        CHECK(f.tensor_order() == std::vector<std::string>({max_name, std::string(64, 'x')}));
        CHECK(f.bytes_by_type().at("F32") == 8);
    }

    for (const std::string key : {"", ".example", "example.", "example..key",
                                  "Example.key", "example.key-name", "example.key name",
                                  "example._key", "example.key_", "example.key__value",
                                  "example.\xc3\xa9", "example.\n"}) {
        HeaderFixture h(0, 1);
        h.metadata(key, T::UINT8);
        h.put(1, 1);
        rejects(h, "invalid GGUF metadata key");
    }
    {
        HeaderFixture h(0, 1);
        h.metadata(std::string(65536, 'a'), T::UINT8);
        h.put(1, 1);
        rejects(h, "GGUF metadata key too long");
    }
    {
        HeaderFixture h(0, 1);
        // An oversized claimed key length is rejected before reading its bytes.
        h.put(65536, 8);
        rejects(h, "GGUF metadata key too long");
    }
    for (const std::string& name : {std::string(65, 'x'), max_name + "x"}) {
        HeaderFixture h(1, 0);
        h.tensor(name, 0);
        rejects(h, "GGUF tensor name too long", 4);
    }
    {
        HeaderFixture h(1, 0);
        h.put(65, 8);
        rejects(h, "GGUF tensor name too long");
    }
    {
        HeaderFixture h(1, 0);
        h.tensor("", 0);
        rejects(h, "empty GGUF tensor name", 4);
    }
}

// Independent scalar-to-UTF-8 fixture encoder. Only legal code points
// are supplied here; malformed byte sequences are constructed separately.
static std::string utf8_fixture(uint32_t scalar) {
    std::string result;
    size_t width = scalar < 0x80 ? 1 : scalar < 0x800 ? 2 : scalar < 0x10000 ? 3 : 4;
    result.resize(width);
    for (size_t i = width; i > 1; --i) {
        result[i - 1] = static_cast<char>(0x80 | (scalar & 0x3f));
        scalar >>= 6;
    }
    const uint32_t prefix = width == 1 ? 0 : width == 2 ? 0xc0 : width == 3 ? 0xe0 : 0xf0;
    result[0] = static_cast<char>(prefix | scalar);
    return result;
}

static void test_gguf_tensor_name_utf8(const fs::path& dir) {
    using T = GGUFValueType;
    const auto path = dir / "tensor_name_utf8.gguf";
    std::vector<uint32_t> scalars = {1, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff,
        0xe000, 0xffff, 0x10000, 0x10ffff, 0xfeff, 0xfdd0};
    std::mt19937 rng(812);
    while (scalars.size() < 1024) {
        const uint32_t scalar = rng() % 0x110000;
        if (scalar != 0 && !(scalar >= 0xd800 && scalar <= 0xdfff))
            scalars.push_back(scalar);
    }
    std::vector<std::string> names;
    for (size_t i = 0; i < scalars.size(); ++i)
        names.push_back("fixture." + std::to_string(i) + "." + utf8_fixture(scalars[i]));
    std::string max_name;
    for (int i = 0; i < 16; ++i) max_name += utf8_fixture(0x10ffff);
    names.push_back(max_name);
    {
        // String-valued metadata is still byte-preserving, even for
        // tokenizer-like byte fragments and arrays containing NUL.
        const std::string opaque("\xff\xc0\0\x80", 4);
        HeaderFixture h(names.size(), 2);
        h.metadata("fixture.bytes", T::STRING);
        h.str(opaque);
        h.metadata("fixture.array", T::ARRAY);
        h.array(T::STRING, 2);
        h.str(opaque);
        h.str("");
        for (size_t i = 0; i < names.size(); ++i) h.tensor(names[i], 32 * i);
        h.write(path, 32, 32 * (names.size() - 1) + 4);
        GGUFFile f(path.string());
        CHECK(f.tensor_order() == names);
        CHECK(f.get("fixture.bytes").as_str() == opaque);
        CHECK(f.get("fixture.array").as_array().size() == 2);
        CHECK(f.get("fixture.array").as_array()[0].as_str() == opaque);
        CHECK(f.get("fixture.array").as_array()[1].as_str().empty());
        for (const auto& name : names) {
            CHECK(f.tensor(name).name == name);
            CHECK(f.tensor(name).nbytes == 4);
        }
    }

    // Isolated continuation bytes, illegal leads, incomplete sequences,
    // ASCII where continuation is required, overlong forms, UTF-16
    // surrogate encodings and values above U+10FFFF.
    std::vector<std::string> bad = {
        "\x80", "\xbf", "\xc0\x80", "\xc1\xbf", "\xc2",
        "\xc2" "A", "\xdf\xc0", "\xe0", "\xe0\xa0", "\xe0\x9f\xbf",
        "\xe1\x80", "\xe1\x80" "B", "\xed\xa0\x80", "\xed\xbf\xbf",
        "\xef\xbf", "\xf0", "\xf0\x90", "\xf0\x90\x80",
        "\xf0\x8f\xbf\xbf", "\xf1\x80\x80" "C", "\xf4\x90\x80\x80",
        "\xf4\xbf\xbf\xbf", "\xf5\x80\x80\x80", "\xf8\x88\x80\x80\x80",
        "\xfc\x84\x80\x80\x80\x80", "\xfe", "\xff"
    };
    for (uint32_t byte = 0x80; byte <= 0xbf; ++byte)
        bad.emplace_back(1, static_cast<char>(byte));
    for (uint32_t byte = 0xf5; byte <= 0xff; ++byte)
        bad.emplace_back(1, static_cast<char>(byte));
    for (const auto& bytes : bad) {
        for (const auto& name : {bytes, "prefix." + bytes, "prefix." + bytes + ".suffix"}) {
            HeaderFixture h(1, 0);
            h.tensor(name, 0);
            h.write(path, 32, 4);
            std::string error;
            try {
                GGUFFile f(path.string());
            } catch (const std::runtime_error& ex) {
                error = ex.what();
            }
            CHECK(error.find("invalid UTF-8 in GGUF tensor name") != std::string::npos);
        }
    }
}

// Whole inventory validation, independent of descriptor order. Payloads
// are inert bytes, with expected lengths from the public block layout.
static void test_gguf_disjoint_tensor_extents(const fs::path& dir) {
    const auto path = dir / "disjoint_extents.gguf";
    struct Extent {
        std::string name;
        GGMLType type;
        uint64_t cols;
        uint64_t rows;
        size_t offset;
        size_t bytes;
    };
    auto make = [](const std::string& name, GGMLType type, uint64_t cols,
                   uint64_t rows, size_t offset) -> Extent {
        size_t bytes = 0;
        switch (type) {
            case GGMLType::F32: bytes = cols * rows * 4; break;
            case GGMLType::F16: bytes = cols * rows * 2; break;
            case GGMLType::Q4_0: bytes = (cols / 32) * rows * 18; break;
            case GGMLType::Q8_0: bytes = (cols / 32) * rows * 34; break;
        }
        return {name, type, cols, rows, offset, bytes};
    };
    size_t accepted = 0, rejected = 0;
    auto check_layout = [&](const std::vector<Extent>& extents, size_t alignment) {
        size_t payload = 0;
        for (const auto& e : extents) payload = std::max(payload, e.offset + e.bytes);
        // Oracle marks individual payload bytes, rather than sorting and
        // comparing interval endpoints as the reader does.
        std::vector<bool> used(payload, false);
        bool overlap = false;
        HeaderFixture h(extents.size(), 1);
        h.metadata("general.alignment", GGUFValueType::UINT32);
        h.put(alignment, 4);
        std::vector<std::string> names;
        std::map<std::string, size_t> bytes_by_type;
        for (const auto& e : extents) {
            h.tensor(e.name, e.offset, e.type, {e.cols, e.rows});
            names.push_back(e.name);
            bytes_by_type[type_name(e.type)] += e.bytes;
            for (size_t i = e.offset; i < e.offset + e.bytes; ++i) {
                if (used[i]) overlap = true;
                used[i] = true;
            }
        }
        h.write(path, alignment, payload, true);
        if (overlap) {
            ++rejected;
            std::string error;
            try {
                GGUFFile f(path.string());
            } catch (const std::runtime_error& ex) {
                error = ex.what();
            }
            CHECK(error.find("overlapping tensor data") != std::string::npos);
            return;
        }
        ++accepted;
        GGUFFile f(path.string());
        CHECK(f.tensor_order() == names);
        CHECK(f.bytes_by_type() == bytes_by_type);
        CHECK(f.alignment() == alignment);
        CHECK(f.file_size() - f.data_offset() == payload);
        for (const auto& e : extents) {
            const auto& view = f.tensor(e.name);
            CHECK(view.type == e.type);
            CHECK(view.shape == std::vector<int64_t>({static_cast<int64_t>(e.rows),
                                                      static_cast<int64_t>(e.cols)}));
            CHECK(view.nbytes == e.bytes);
            bool exact = view.nbytes == e.bytes;
            for (size_t i = 0; exact && i < e.bytes; ++i) {
                const size_t at = e.offset + i;
                exact = view.data[i] == static_cast<uint8_t>(at * 73 + at / 251 + 19);
            }
            CHECK(exact);
        }
    };
    const auto f32 = GGMLType::F32, f16 = GGMLType::F16;
    const auto q4 = GGMLType::Q4_0, q8 = GGMLType::Q8_0;
    // Equal starts, nested payload, and partial overlap of differently
    // sized encodings, including descriptors listed in reverse order.
    check_layout({make("a", f32, 8, 1, 0), make("b", f32, 8, 1, 0)}, 32);
    check_layout({make("b", q4, 32, 1, 32), make("a", f32, 32, 1, 0)}, 32);
    check_layout({make("a", f16, 32, 1, 0), make("b", q8, 64, 1, 32)}, 32);
    check_layout({make("b", q8, 64, 1, 32), make("a", f16, 32, 1, 0)}, 32);
    // Exact contact, padded gap, reordered records, and exact EOF.
    check_layout({make("right", q4, 32, 1, 32), make("left", f32, 8, 1, 0)}, 32);
    check_layout({make("end", q8, 32, 1, 192), make("start", q4, 32, 1, 32),
                  make("middle", f16, 9, 1, 128)}, 32);
    check_layout({}, 64);
    const GGMLType types[] = {f32, f16, q4, q8};
    std::mt19937 rng(0x47475546);
    for (size_t alignment : {size_t{32}, size_t{64}, size_t{128}}) {
        for (int trial = 0; trial < 128; ++trial) {
            std::vector<Extent> extents;
            size_t cursor = 0;
            const size_t count = 2 + rng() % 9;
            for (size_t i = 0; i < count; ++i) {
                const auto type = types[rng() % 4];
                const uint64_t cols = (type == q4 || type == q8) ?
                    (1 + rng() % 4) * 32 : 1 + rng() % 40;
                const uint64_t rows = 1 + rng() % 4;
                // Half are constructed without overlap, half are
                // unconstrained aligned intervals. Shuffle both.
                const size_t offset = trial % 2 ? alignment * (rng() % 16)
                    : cursor + alignment * (rng() % 3);
                extents.push_back(make("tensor." + std::to_string(i), type, cols, rows, offset));
                const size_t end = offset + extents.back().bytes;
                cursor = ((end + alignment - 1) / alignment) * alignment;
            }
            std::shuffle(extents.begin(), extents.end(), rng);
            check_layout(extents, alignment);
        }
    }
    CHECK(accepted + rejected == 391);
    CHECK(accepted >= 195);
    CHECK(rejected >= 100);
    std::printf("  disjoint GGUF layouts: %zu accepted, %zu rejected\n", accepted, rejected);
}

static void test_synthetic_model(const fs::path& dir) {
    for (GGMLType t : {GGMLType::F32, GGMLType::Q8_0, GGMLType::Q4_0}) {
        const std::string path = (dir / (std::string("synthetic_") + type_name(t) + ".gguf")).string();
        SyntheticModelSpec spec;
        spec.weight_type = t;
        write_synthetic_model(path, spec);
        GGUFFile f(path);
        CHECK(f.tensors().size() == 4 + 3 * 6 + 3 + 2 * 8);
        const HParams hp = HParams::from_gguf(f);
        CHECK(hp.n_experts == 8 && hp.n_experts_used == 2 && hp.n_dense_layers == 1);
        EngineOptions exact;
        exact.kv_precision = KVPrecision::F32;
        exact.quantize_activations = false;
        exact.record_routing = true;
        Engine e(f, exact);
        auto logits = e.prefill({5, 9, 2, 7});
        CHECK(static_cast<int>(logits.size()) == spec.vocab);
        bool finite = true;
        for (float v : logits) finite &= std::isfinite(v);
        CHECK(finite);
        CHECK(e.routing_trace().size() == 4);
        CHECK(e.routing_trace()[0].size() == 2 * 2);  // 2 MoE layers x top-2
        for (auto& tok : e.routing_trace())
            for (int ex : tok) CHECK(ex >= 0 && ex < 8);

        // Admission policy only changes *where* an expert runs, never the result.
        for (Admission adm : {Admission::Always, Admission::SecondTouch}) {
            EngineOptions cached = exact;
            cached.expert_cache_bytes = 1 << 16;
            cached.cache_admission = adm;
            Engine ec(f, cached);
            auto lc = ec.prefill({5, 9, 2, 7});
            float worst = 0.0f;
            for (size_t i = 0; i < lc.size(); ++i) worst = std::max(worst, std::fabs(lc[i] - logits[i]));
            CHECK(worst == 0.0f);
            if (adm == Admission::SecondTouch) CHECK(ec.expert_cache()->stats().deferred > 0);
        }

        const auto plan = plan_residency(f, 1 << 20, 0, 0);
        CHECK(plan.n_routed_experts == 16);
        CHECK(plan.resident_fits);
        CHECK(plan.routed_expert_bytes > 0);
    }
}

static void test_cuda(const fs::path& dir) {
    const CudaInfo& ci = cuda_info();
    if (!ci.available) {
        std::printf("  SKIP (cuda unavailable: %s)\n", ci.reason.c_str());
        return;
    }
    std::printf("  device %s sm_%d%d via %s\n", ci.device.c_str(), ci.cc_major, ci.cc_minor, ci.nvrtc.c_str());
    const int64_t rows = 77, cols = 256;
    auto w = randn(static_cast<size_t>(rows * cols), 21, 0.05f);
    auto x = randn(static_cast<size_t>(cols), 22);
    for (GGMLType t : {GGMLType::F32, GGMLType::F16, GGMLType::Q8_0, GGMLType::Q4_0}) {
        std::vector<uint8_t> buf(type_nbytes(t, rows * cols));
        for (int64_t r = 0; r < rows; ++r) {
            uint8_t* dst = buf.data() + r * type_nbytes(t, cols);
            const float* src = &w[static_cast<size_t>(r * cols)];
            if (t == GGMLType::F32) std::memcpy(dst, src, cols * 4);
            if (t == GGMLType::F16)
                for (int64_t i = 0; i < cols; ++i) reinterpret_cast<uint16_t*>(dst)[i] = fp32_to_fp16(src[i]);
            if (t == GGMLType::Q8_0) kernels::quantize_row_q8_0(src, reinterpret_cast<BlockQ8_0*>(dst), cols);
            if (t == GGMLType::Q4_0) kernels::quantize_row_q4_0(src, reinterpret_cast<BlockQ4_0*>(dst), cols);
        }
        TensorView v{"w", t, {rows, cols}, buf.data(), buf.size()};
        std::vector<float> cpu(static_cast<size_t>(rows)), gpu(static_cast<size_t>(rows));
        kernels::matvec(v, x.data(), cpu.data(), false, 1);  // exact (float activations) CPU path
        cuda_matvec(v, x.data(), gpu.data());
        double err = 0;
        for (int64_t r = 0; r < rows; ++r) err = std::max(err, static_cast<double>(std::fabs(cpu[static_cast<size_t>(r)] - gpu[static_cast<size_t>(r)])));
        std::printf("  gpu gemv %-5s max |cpu-gpu| = %.2e\n", type_name(t), err);
        CHECK(err < 1e-4);
    }
    // Whole-model: experts in VRAM must reproduce the CPU logits.
    const std::string path = (dir / "synthetic_cuda_q4.gguf").string();
    SyntheticModelSpec spec;
    spec.weight_type = GGMLType::Q4_0;
    write_synthetic_model(path, spec);
    GGUFFile f(path);
    EngineOptions cpu_opts;
    cpu_opts.kv_precision = KVPrecision::F32;
    cpu_opts.quantize_activations = false;
    EngineOptions gpu_opts = cpu_opts;
    gpu_opts.cuda_experts = true;
    gpu_opts.expert_cache_bytes = host_expert(f, 1, 0).bytes() * 5;
    Engine ec(f, cpu_opts), eg(f, gpu_opts);
    const std::vector<int> toks = {1, 7, 3, 9, 4, 4, 2, 8};
    auto lc = ec.prefill(toks), lg = eg.prefill(toks);
    double err = 0;
    for (size_t i = 0; i < lc.size(); ++i) err = std::max(err, static_cast<double>(std::fabs(lc[i] - lg[i])));
    std::printf("  engine cpu vs cuda-experts max |dlogit| = %.2e, %s\n", err, eg.expert_cache()->backend().name().c_str());
    CHECK(err < 1e-4);
    CHECK(eg.expert_cache()->stats().misses > 0);
    CHECK(eg.expert_cache()->stats().evictions > 0);
}

int main() {
    const fs::path dir = fs::temp_directory_path() / "prometheus_cpp_tests";
    fs::create_directories(dir);
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"fp16", test_fp16},
        {"quant_roundtrip", test_quant_roundtrip},
        {"simd_matches_scalar", test_simd_matches_scalar},
        {"matvec_threads_and_types", test_matvec_threads_and_types},
        {"thread_pool_stress", test_thread_pool_stress},
        {"rope", test_rope},
        {"kv_cache", test_kv_cache},
        {"lru_cache", test_lru_cache},
        {"gguf_tensor_extents", [&] { test_gguf_tensor_extents(dir); }},
        {"mapped_input", [&] { test_mapped_input(dir); }},
        {"gguf_header_records", [&] { test_gguf_header_records(dir); }},
        {"gguf_diagnostic_text", [&] { test_gguf_diagnostic_text(dir); }},
        {"gguf_diagnostic_numbers", [&] { test_gguf_diagnostic_numbers(dir); }},
        {"gguf_diagnostic_array_limits", [&] { test_gguf_diagnostic_array_limits(dir); }},
        {"gguf_identifier_bounds", [&] { test_gguf_identifier_bounds(dir); }},
        {"gguf_tensor_name_utf8", [&] { test_gguf_tensor_name_utf8(dir); }},
        {"gguf_disjoint_tensor_extents", [&] { test_gguf_disjoint_tensor_extents(dir); }},
        {"synthetic_model", [&] { test_synthetic_model(dir); }},
        {"cuda", [&] { test_cuda(dir); }},
    };
    std::printf("cpu: %s\n", kernels::detect_cpu().summary().c_str());
    for (auto& [name, fn] : tests) {
        const int before = g_failures;
        try {
            fn();
        } catch (const std::exception& ex) {
            ++g_failures;
            std::fprintf(stderr, "  EXCEPTION in %s: %s\n", name, ex.what());
        }
        std::printf("[%s] %s\n", g_failures == before ? "PASS" : "FAIL", name);
    }
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
