// Single-stream decoder for PROMETHEUS GGUF files (general.architecture = "prometheus").
//
// Per token:  embed -> [RMSNorm -> GQA attention (YaRN RoPE, paged KV) -> residual
//             -> RMSNorm -> dense SwiGLU | (sigmoid router + bias top-k + routed
//             experts via ExpertCache + fused shared experts)] x L -> RMSNorm -> LM head.
//
// Numerics mirror prometheus/model/*.py exactly (including YaRN mscale on cos/sin
// and gate values taken from the *unshifted* router scores).  The Python test
// tests/test_cpp_runtime.py checks logits against PyTorch for F32/Q8_0/Q4_0 files.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gguf_loader.hpp"
#include "kv_cache.hpp"
#include "moe_offload.hpp"
#include "tensor.hpp"

namespace prometheus {

struct HParams {
    int vocab_size = 0;
    int hidden = 0;
    int n_layers = 0;
    int n_dense_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int n_experts = 0;
    int n_experts_used = 0;
    int n_shared_experts = 0;
    int expert_ffn = 0;
    int dense_ffn = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    float route_scale = 1.0f;
    bool sigmoid_gate = true;
    float rope_mscale = 1.0f;
    std::string rope_scaling = "none";
    static HParams from_gguf(const GGUFFile& f);
    std::string summary() const;
};

struct EngineOptions {
    KVPrecision kv_precision = KVPrecision::Q8_0;
    bool quantize_activations = true;  // Q8_0 activations + integer SIMD dots for quantised weights
    size_t expert_cache_bytes = 0;     // 0 = stream routed experts straight from the mmap
    bool cuda_experts = false;         // LRU expert cache in VRAM + expert FFNs on the GPU
    Admission cache_admission = Admission::Always;  // SecondTouch: first miss runs on the CPU
    int64_t max_tokens = 4096;
    int n_threads = 0;
    bool record_routing = false;
};

class Engine {
public:
    Engine(const GGUFFile& file, EngineOptions opts = {});

    // The memory-mapped model.  Every weight TensorView aliases this mapping
    // (zero-copy), so the GGUFFile must outlive the Engine.
    const GGUFFile& file() const noexcept { return file_; }

    // Run one token at the current position; returns vocab logits.
    std::vector<float> forward(int token);
    // Run a prompt; returns the logits of the final token.
    std::vector<float> prefill(const std::vector<int>& tokens);
    int greedy_next(const std::vector<float>& logits) const;

    int64_t position() const { return pos_; }
    void reset();
    void rollback(int64_t n_tokens);  // drop the cache after n_tokens

    const HParams& hparams() const { return hp_; }
    const ExpertCache* expert_cache() const { return cache_.get(); }
    const PagedKVCache& kv_cache() const { return kv_; }
    // routing_trace()[t][l*k + j] = expert chosen for token t in MoE layer l (if recorded)
    const std::vector<std::vector<int>>& routing_trace() const { return trace_; }

private:
    struct Layer {
        std::vector<float> attn_norm, ffn_norm;           // small vectors, kept as f32
        TensorView wq, wk, wv, wo;
        bool moe = false;
        TensorView ffn_gate, ffn_up, ffn_down;            // dense
        TensorView router;                                 // MoE [E, H]
        std::vector<float> router_bias;                    // aux-loss-free balance bias [E]
        TensorView gate_exps, up_exps, down_exps;          // MoE (3-D)
        TensorView gate_sh, up_sh, down_sh;                // shared experts (fused)
        bool has_shared = false;
    };

    void mlp_dense(const Layer& L, const float* x, float* out);
    void mlp_moe(int layer, const Layer& L, const float* x, float* out, std::vector<int>* trace);
    void swiglu(const TensorView& g, const TensorView& u, const TensorView& d, const float* x, float* out);
    std::vector<float> f32(const TensorView& t) const;

    const GGUFFile& file_;
    EngineOptions opts_;
    HParams hp_;
    std::vector<Layer> layers_;
    TensorView tok_embd_, output_;
    std::vector<float> out_norm_;
    std::vector<float> inv_freq_;
    PagedKVCache kv_;
    std::unique_ptr<ExpertCache> cache_;
    int64_t pos_ = 0;
    std::vector<std::vector<int>> trace_;
};

// Write a complete, randomly initialised PROMETHEUS GGUF (no Python needed).
// Used by `prometheus-run selftest` and the C++ unit tests.
struct SyntheticModelSpec {
    int vocab = 128, hidden = 64, layers = 3, dense_layers = 1, heads = 2, kv_heads = 1, head_dim = 32;
    int experts = 8, experts_used = 2, shared = 1, expert_ffn = 32, dense_ffn = 64;
    GGMLType weight_type = GGMLType::Q8_0;
    uint32_t seed = 1234;
};
void write_synthetic_model(const std::string& path, const SyntheticModelSpec& spec);

}  // namespace prometheus
