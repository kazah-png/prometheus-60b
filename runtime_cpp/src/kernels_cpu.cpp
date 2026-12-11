// CPU kernels: fp16 conversion, Q8_0/Q4_0 (de)quantisation, SIMD dot products.
//
// Every SIMD path has an always-compiled scalar twin; runtime_cpp/tests checks
// that both agree on random data, so an AVX2 bug cannot hide behind "fast".
#include "tensor.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>

#if defined(__AVX2__)
#include <immintrin.h>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace prometheus {

// --------------------------------------------------------------------------
// Types
// --------------------------------------------------------------------------
const char* type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32: return "F32";
        case GGMLType::F16: return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q8_0: return "Q8_0";
    }
    return "?";
}

bool is_quantized(GGMLType t) { return t == GGMLType::Q4_0 || t == GGMLType::Q8_0; }

size_t type_nbytes(GGMLType t, int64_t n) {
    switch (t) {
        case GGMLType::F32: return static_cast<size_t>(n) * 4;
        case GGMLType::F16: return static_cast<size_t>(n) * 2;
        case GGMLType::Q8_0:
            if (n % QK) throw std::runtime_error("Q8_0 tensor width not a multiple of 32");
            return static_cast<size_t>(n / QK) * sizeof(BlockQ8_0);
        case GGMLType::Q4_0:
            if (n % QK) throw std::runtime_error("Q4_0 tensor width not a multiple of 32");
            return static_cast<size_t>(n / QK) * sizeof(BlockQ4_0);
    }
    throw std::runtime_error("unknown ggml type");
}

TensorView TensorView::slice_rows(int64_t first_row, int64_t n_rows) const {
    if (first_row < 0 || first_row + n_rows > rows()) throw std::out_of_range("slice_rows out of range");
    TensorView v;
    v.name = name;
    v.type = type;
    v.shape = {n_rows, cols()};
    v.data = row(first_row);
    v.nbytes = static_cast<size_t>(n_rows) * row_bytes();
    return v;
}

TensorView TensorView::expert(int64_t e) const {
    if (shape.size() != 3) throw std::runtime_error(name + ": expert() needs a 3-D tensor");
    const int64_t r = shape[1];
    TensorView v = slice_rows(e * r, r);
    v.name = name + "[" + std::to_string(e) + "]";
    return v;
}

// --------------------------------------------------------------------------
// fp16
// --------------------------------------------------------------------------
float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // subnormal -> normalise
            int e = -1;
            do {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0);
            mant &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(112 - e) << 23) | (mant << 13);
        }
    } else if (exp == 0x1f) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x007fffffu;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu);
    if (exp == 0xff) return static_cast<uint16_t>(sign | (mant ? 0x7e00u : 0x7c00u));
    const int32_t e = exp - 127 + 15;
    if (e >= 0x1f) return static_cast<uint16_t>(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - e;
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u))) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    uint32_t half = (static_cast<uint32_t>(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;  // carry may round up to inf
    return static_cast<uint16_t>(sign | half);
}

namespace kernels {

// --------------------------------------------------------------------------
// CPU feature detection
// --------------------------------------------------------------------------
std::string CpuFeatures::summary() const {
    std::ostringstream os;
    os << "avx2=" << avx2 << " fma=" << fma << " f16c=" << f16c << " avx512f=" << avx512f << " neon=" << neon
       << " compiled_avx2=" << compiled_avx2;
    return os.str();
}

CpuFeatures detect_cpu() {
    CpuFeatures f;
#if defined(__AVX2__)
    f.compiled_avx2 = true;
#endif
#if defined(__ARM_NEON)
    f.neon = true;
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int r[4];
    __cpuid(r, 1);
    f.fma = (r[2] >> 12) & 1;
    f.f16c = (r[2] >> 29) & 1;
    __cpuidex(r, 7, 0);
    f.avx2 = (r[1] >> 5) & 1;
    f.avx512f = (r[1] >> 16) & 1;
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    f.avx2 = __builtin_cpu_supports("avx2");
    f.fma = __builtin_cpu_supports("fma");
    f.avx512f = __builtin_cpu_supports("avx512f");
    f.f16c = f.avx2;  // every AVX2 CPU in practice ships F16C
#endif
    return f;
}

// --------------------------------------------------------------------------
// Quantisation
// --------------------------------------------------------------------------
void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t n) {
    if (n % QK) throw std::runtime_error("quantize_row_q8_0: n % 32 != 0");
    for (int64_t b = 0; b < n / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0.0f;
        for (int j = 0; j < QK; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        y[b].d = fp32_to_fp16(d);
        for (int j = 0; j < QK; ++j) {
            const float v = std::nearbyint(xb[j] * id);  // half-to-even, like numpy
            y[b].qs[j] = static_cast<int8_t>(std::clamp(v, -127.0f, 127.0f));
        }
    }
}

void quantize_row_q4_0(const float* x, BlockQ4_0* y, int64_t n) {
    if (n % QK) throw std::runtime_error("quantize_row_q4_0: n % 32 != 0");
    for (int64_t b = 0; b < n / QK; ++b) {
        const float* xb = x + b * QK;
        float amax = 0.0f, maxv = 0.0f;
        for (int j = 0; j < QK; ++j) {
            if (std::fabs(xb[j]) > amax) {
                amax = std::fabs(xb[j]);
                maxv = xb[j];
            }
        }
        const float d = maxv / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        y[b].d = fp32_to_fp16(d);
        for (int j = 0; j < QK / 2; ++j) {
            const int q0 = std::min(15, static_cast<int>(static_cast<int8_t>(xb[j] * id + 8.5f)));
            const int q1 = std::min(15, static_cast<int>(static_cast<int8_t>(xb[j + 16] * id + 8.5f)));
            y[b].qs[j] = static_cast<uint8_t>(std::max(0, q0) | (std::max(0, q1) << 4));
        }
    }
}

void dequantize_row(GGMLType t, const uint8_t* src, float* dst, int64_t n) {
    switch (t) {
        case GGMLType::F32:
            std::memcpy(dst, src, static_cast<size_t>(n) * 4);
            return;
        case GGMLType::F16: {
            const auto* h = reinterpret_cast<const uint16_t*>(src);
            for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(h[i]);
            return;
        }
        case GGMLType::Q8_0: {
            const auto* b = reinterpret_cast<const BlockQ8_0*>(src);
            for (int64_t i = 0; i < n / QK; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < QK; ++j) dst[i * QK + j] = d * b[i].qs[j];
            }
            return;
        }
        case GGMLType::Q4_0: {
            const auto* b = reinterpret_cast<const BlockQ4_0*>(src);
            for (int64_t i = 0; i < n / QK; ++i) {
                const float d = fp16_to_fp32(b[i].d);
                for (int j = 0; j < QK / 2; ++j) {
                    dst[i * QK + j] = d * (static_cast<int>(b[i].qs[j] & 0x0F) - 8);
                    dst[i * QK + j + 16] = d * (static_cast<int>(b[i].qs[j] >> 4) - 8);
                }
            }
            return;
        }
    }
    throw std::runtime_error("dequantize_row: unsupported type");
}

// --------------------------------------------------------------------------
// Dot products
// --------------------------------------------------------------------------
#if defined(__AVX2__)
static inline float hsum256(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    __m128 s = _mm_add_ps(lo, sh);
    sh = _mm_movehl_ps(sh, s);
    s = _mm_add_ss(s, sh);
    return _mm_cvtss_f32(s);
}

// Signed int8 x int8 dot of 32 lanes -> 8 int32 partial sums as floats.
// |q| <= 127 is guaranteed by the quantisers (no -128), so maddubs cannot saturate.
static inline __m256 mul_sum_i8(__m256i a, __m256i b) {
    const __m256i ax = _mm256_sign_epi8(a, a);
    const __m256i sy = _mm256_sign_epi8(b, a);
    const __m256i dot16 = _mm256_maddubs_epi16(ax, sy);
    const __m256i dot32 = _mm256_madd_epi16(dot16, _mm256_set1_epi16(1));
    return _mm256_cvtepi32_ps(dot32);
}
#endif

float dot_f32_scalar(const float* a, const float* b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) acc += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(acc);
}

float dot_f32(const float* a, const float* b, int64_t n) {
#if defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    float s = hsum256(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
#endif
}

float dot_f16_f32(const uint16_t* a, const float* b, int64_t n) {
    float s = 0.0f;
    for (int64_t i = 0; i < n; ++i) s += fp16_to_fp32(a[i]) * b[i];
    return s;
}

float dot_q8_0_f32(const BlockQ8_0* w, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK; ++b) {
        float part = 0.0f;
        for (int j = 0; j < QK; ++j) part += static_cast<float>(w[b].qs[j]) * x[b * QK + j];
        s += fp16_to_fp32(w[b].d) * part;
    }
    return s;
}

float dot_q4_0_f32(const BlockQ4_0* w, const float* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK; ++b) {
        float part = 0.0f;
        const float* xb = x + b * QK;
        for (int j = 0; j < QK / 2; ++j) {
            part += static_cast<float>(static_cast<int>(w[b].qs[j] & 0x0F) - 8) * xb[j];
            part += static_cast<float>(static_cast<int>(w[b].qs[j] >> 4) - 8) * xb[j + 16];
        }
        s += fp16_to_fp32(w[b].d) * part;
    }
    return s;
}

float dot_q8_0_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK; ++b) {
        int32_t acc = 0;
        for (int j = 0; j < QK; ++j) acc += static_cast<int32_t>(w[b].qs[j]) * x[b].qs[j];
        s += fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d) * static_cast<float>(acc);
    }
    return s;
}

float dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int64_t n) {
    float s = 0.0f;
    for (int64_t b = 0; b < n / QK; ++b) {
        int32_t acc = 0;
        for (int j = 0; j < QK / 2; ++j) {
            acc += (static_cast<int32_t>(w[b].qs[j] & 0x0F) - 8) * x[b].qs[j];
            acc += (static_cast<int32_t>(w[b].qs[j] >> 4) - 8) * x[b].qs[j + 16];
        }
        s += fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d) * static_cast<float>(acc);
    }
    return s;
}

float dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (int64_t b = 0; b < n / QK; ++b) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w[b].qs));
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
        const float d = fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8(a, v), acc);
    }
    return hsum256(acc);
#else
    return dot_q8_0_q8_0_scalar(w, x, n);
#endif
}

float dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, int64_t n) {
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    for (int64_t b = 0; b < n / QK; ++b) {
        const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs));
        const __m128i lo = _mm_and_si128(raw, mask);                     // weights 0..15
        const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);  // weights 16..31
        const __m256i a = _mm256_sub_epi8(_mm256_set_m128i(hi, lo), eight);
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
        const float d = fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), mul_sum_i8(a, v), acc);
    }
    return hsum256(acc);
#else
    return dot_q4_0_q8_0_scalar(w, x, n);
#endif
}

// --------------------------------------------------------------------------
// Persistent worker pool.  Spawning threads per matvec cost ~1 ms per token
// on the debug model (about 100 matvecs x 12 thread creations); a pool turns
// that into a condition-variable wake-up.  The pool is intentionally leaked:
// joining workers from a static destructor during process exit is unsafe.
// --------------------------------------------------------------------------
namespace {
class ThreadPool {
public:
    explicit ThreadPool(int n) {
        for (int i = 0; i < n; ++i) workers_.emplace_back([this] { loop(); });
        for (auto& w : workers_) w.detach();
    }
    int size() const { return static_cast<int>(workers_.size()) + 1; }  // + calling thread

    // Run fn(0..n_tasks-1); the caller participates and returns when all are done.
    void run(int n_tasks, const std::function<void(int)>& fn) {
        std::lock_guard<std::mutex> call_lock(call_mutex_);  // one parallel region at a time
        Region r;
        {
            std::lock_guard<std::mutex> lk(m_);
            r = {++generation_, n_tasks, &fn};
            region_ = r;
            remaining_ = n_tasks;
            // Tickets are tagged with the generation, so a straggler still
            // looping on the previous region can never claim an index here.
            ticket_.store(r.gen << 32);
        }
        cv_.notify_all();
        work(r);
        std::unique_lock<std::mutex> lk(m_);
        done_cv_.wait(lk, [this] { return remaining_ == 0; });
    }

private:
    struct Region {
        uint64_t gen = 0;
        int n = 0;
        const std::function<void(int)>* fn = nullptr;
    };

    void work(const Region& r) {
        for (;;) {
            uint64_t v = ticket_.load();
            if ((v >> 32) != r.gen) return;  // region already replaced
            const auto idx = static_cast<int>(v & 0xffffffffu);
            if (idx >= r.n) return;
            if (!ticket_.compare_exchange_weak(v, v + 1)) continue;
            (*r.fn)(idx);
            std::lock_guard<std::mutex> lk(m_);
            if (--remaining_ == 0) done_cv_.notify_all();
        }
    }

    void loop() {
        uint64_t seen = 0;
        for (;;) {
            Region r;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_.wait(lk, [&] { return generation_ != seen; });
                seen = generation_;
                r = region_;  // snapshot taken under the lock
            }
            work(r);
        }
    }

    std::vector<std::thread> workers_;
    std::mutex call_mutex_, m_;
    std::condition_variable cv_, done_cv_;
    Region region_;
    uint64_t generation_ = 0;
    int remaining_ = 0;  // guarded by m_
    std::atomic<uint64_t> ticket_{0};
};

ThreadPool& pool() {
    static ThreadPool* p = new ThreadPool(static_cast<int>(std::max(1u, std::thread::hardware_concurrency())) - 1);
    return *p;
}
}  // namespace

// --------------------------------------------------------------------------
// matvec
// --------------------------------------------------------------------------
static void matvec_rows(const TensorView& w, const float* x, const BlockQ8_0* xq, float* y, int64_t r0,
                        int64_t r1) {
    const int64_t n = w.cols();
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t* row = w.row(r);
        switch (w.type) {
            case GGMLType::F32: y[r] = dot_f32(reinterpret_cast<const float*>(row), x, n); break;
            case GGMLType::F16: y[r] = dot_f16_f32(reinterpret_cast<const uint16_t*>(row), x, n); break;
            case GGMLType::Q8_0:
                y[r] = xq ? dot_q8_0_q8_0(reinterpret_cast<const BlockQ8_0*>(row), xq, n)
                          : dot_q8_0_f32(reinterpret_cast<const BlockQ8_0*>(row), x, n);
                break;
            case GGMLType::Q4_0:
                y[r] = xq ? dot_q4_0_q8_0(reinterpret_cast<const BlockQ4_0*>(row), xq, n)
                          : dot_q4_0_f32(reinterpret_cast<const BlockQ4_0*>(row), x, n);
                break;
        }
    }
}

void matvec(const TensorView& w, const float* x, float* y, bool quantize_activations, int n_threads) {
    const int64_t rows = w.rows();
    const int64_t n = w.cols();
    std::vector<BlockQ8_0> xq;
    const BlockQ8_0* xqp = nullptr;
    if (quantize_activations && is_quantized(w.type)) {
        xq.resize(static_cast<size_t>(n / QK));
        quantize_row_q8_0(x, xq.data(), n);
        xqp = xq.data();
    }
    if (n_threads <= 0) n_threads = pool().size();
    // Fan out only when the work amortises a pool wake-up (~5-10 us).
    const bool parallel = n_threads > 1 && rows >= 64 && rows * n >= (1 << 16);
    if (!parallel) {
        matvec_rows(w, x, xqp, y, 0, rows);
        return;
    }
    // ~4 chunks per thread for load balance; chunk rows stay contiguous.
    const int n_chunks = static_cast<int>(std::min<int64_t>(rows / 16, static_cast<int64_t>(n_threads) * 4));
    const int64_t chunk = (rows + n_chunks - 1) / n_chunks;
    pool().run(n_chunks, [&](int c) {
        const int64_t r0 = c * chunk, r1 = std::min(rows, r0 + chunk);
        if (r0 < r1) matvec_rows(w, x, xqp, y, r0, r1);
    });
}

// --------------------------------------------------------------------------
// Elementwise
// --------------------------------------------------------------------------
void rmsnorm(const float* x, const float* weight, float* out, int64_t n, float eps) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (int64_t i = 0; i < n; ++i) out[i] = x[i] * inv * weight[i];
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void silu_mul_inplace(float* gate, const float* up, int64_t n) {
    for (int64_t i = 0; i < n; ++i) gate[i] = gate[i] * sigmoid(gate[i]) * up[i];
}

void softmax_inplace(float* x, int64_t n) {
    float m = x[0];
    for (int64_t i = 1; i < n; ++i) m = std::max(m, x[i]);
    double s = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - m);
        s += x[i];
    }
    const float inv = static_cast<float>(1.0 / s);
    for (int64_t i = 0; i < n; ++i) x[i] *= inv;
}

void rope_inplace(float* x, int64_t head_dim, int64_t pos, const float* inv_freq, float mscale) {
    const int64_t half = head_dim / 2;
    for (int64_t i = 0; i < half; ++i) {
        // float32 angle, mirroring torch.outer(pos.float(), inv_freq) in rope.py
        const float theta = static_cast<float>(pos) * inv_freq[i];
        const float c = std::cos(theta) * mscale;
        const float s = std::sin(theta) * mscale;
        const float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

}  // namespace kernels
}  // namespace prometheus
