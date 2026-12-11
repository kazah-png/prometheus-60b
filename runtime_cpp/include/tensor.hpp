// PROMETHEUS-60B runtime — tensor views, ggml block formats and CPU kernels.
//
// Block layouts are byte-identical to ggml / prometheus/quantization/quantize_gguf.py:
//   Q8_0: fp16 d + int8 qs[32]                 (34 bytes / 32 weights = 8.5 bpw)
//   Q4_0: fp16 d + uint8 qs[16] (lo: w[j], hi: w[j+16], value = d*(q-8))  (4.5 bpw)
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace prometheus {

enum class GGMLType : uint32_t { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8 };

constexpr int QK = 32;

#pragma pack(push, 1)
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[QK];
};
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[QK / 2];
};
#pragma pack(pop)
static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block must be 18 bytes");

const char* type_name(GGMLType t);
bool is_quantized(GGMLType t);
// Bytes needed to store `n` elements of type `t` (n must be a multiple of 32 for quant types).
size_t type_nbytes(GGMLType t, int64_t n);

// IEEE half <-> float, bit-exact with numpy's float16 round-to-nearest-even.
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

// Non-owning view into (usually memory-mapped) tensor storage.
struct TensorView {
    std::string name;
    GGMLType type = GGMLType::F32;
    std::vector<int64_t> shape;  // numpy order: last dimension is contiguous
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    int64_t cols() const { return shape.empty() ? 1 : shape.back(); }
    int64_t rows() const { return cols() ? numel() / cols() : 0; }
    size_t row_bytes() const { return type_nbytes(type, cols()); }
    const uint8_t* row(int64_t r) const { return data + static_cast<size_t>(r) * row_bytes(); }
    // Sub-matrix [first_row, first_row + n_rows) as a 2-D view (used for expert slices).
    TensorView slice_rows(int64_t first_row, int64_t n_rows) const;
    // View of matrix `e` inside a 3-D [E, R, C] tensor.
    TensorView expert(int64_t e) const;
};

// Owning dense float buffer used for activations.
struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
    Tensor() = default;
    explicit Tensor(std::vector<int64_t> s) : shape(std::move(s)) {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        data.assign(static_cast<size_t>(n), 0.0f);
    }
    float* ptr() { return data.data(); }
    const float* ptr() const { return data.data(); }
    size_t size() const { return data.size(); }
};

namespace kernels {

struct CpuFeatures {
    bool avx2 = false;
    bool fma = false;
    bool f16c = false;
    bool avx512f = false;
    bool neon = false;
    bool compiled_avx2 = false;  // whether this binary contains the AVX2 paths
    std::string summary() const;
};
CpuFeatures detect_cpu();

// --- quantisation -------------------------------------------------------
void quantize_row_q8_0(const float* x, BlockQ8_0* y, int64_t n);
void quantize_row_q4_0(const float* x, BlockQ4_0* y, int64_t n);
void dequantize_row(GGMLType t, const uint8_t* src, float* dst, int64_t n);

// --- dot products (n = number of weights) --------------------------------
float dot_f32(const float* a, const float* b, int64_t n);
float dot_f16_f32(const uint16_t* a, const float* b, int64_t n);
float dot_q8_0_f32(const BlockQ8_0* w, const float* x, int64_t n);
float dot_q4_0_f32(const BlockQ4_0* w, const float* x, int64_t n);
// Integer paths: weights x Q8_0-quantised activations (llama.cpp style).
float dot_q8_0_q8_0(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n);
float dot_q4_0_q8_0(const BlockQ4_0* w, const BlockQ8_0* x, int64_t n);
// Scalar references, always compiled; used to cross-check the SIMD paths.
float dot_q8_0_q8_0_scalar(const BlockQ8_0* w, const BlockQ8_0* x, int64_t n);
float dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int64_t n);
float dot_f32_scalar(const float* a, const float* b, int64_t n);

// y[r] = W[r,:] . x  for a 2-D weight view. When `quantize_activations` is set
// and W is Q8_0/Q4_0, x is quantised once to Q8_0 and the integer kernels run.
void matvec(const TensorView& w, const float* x, float* y, bool quantize_activations = true,
            int n_threads = 0);

// --- elementwise ---------------------------------------------------------
void rmsnorm(const float* x, const float* weight, float* out, int64_t n, float eps);
void silu_mul_inplace(float* gate, const float* up, int64_t n);  // gate = silu(gate) * up
void softmax_inplace(float* x, int64_t n);
float sigmoid(float x);
// Non-interleaved (rotate_half) RoPE on one head vector of length head_dim.
void rope_inplace(float* x, int64_t head_dim, int64_t pos, const float* inv_freq, float mscale);

}  // namespace kernels
}  // namespace prometheus
