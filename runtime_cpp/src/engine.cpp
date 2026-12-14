#include "engine.hpp"

#include "cuda_backend.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace prometheus {

// --------------------------------------------------------------------------
// Hyper-parameters
// --------------------------------------------------------------------------
HParams HParams::from_gguf(const GGUFFile& f) {
    const std::string arch = f.get_str("general.architecture", "");
    if (arch != "prometheus") throw std::runtime_error("unsupported architecture '" + arch + "'");
    auto u = [&](const char* k, uint64_t d = 0) { return static_cast<int>(f.get_u64("prometheus." + std::string(k), d)); };
    HParams h;
    h.vocab_size = u("vocab_size");
    h.hidden = u("embedding_length");
    h.n_layers = u("block_count");
    h.n_dense_layers = u("leading_dense_block_count");
    h.n_heads = u("attention.head_count");
    h.n_kv_heads = u("attention.head_count_kv");
    h.head_dim = u("attention.key_length", h.n_heads ? h.hidden / h.n_heads : 0);
    h.n_experts = u("expert_count");
    h.n_experts_used = u("expert_used_count");
    h.n_shared_experts = u("expert_shared_count");
    h.expert_ffn = u("expert_feed_forward_length");
    h.dense_ffn = u("feed_forward_length");
    h.context_length = static_cast<int64_t>(f.get_u64("prometheus.context_length", 4096));
    h.rms_eps = static_cast<float>(f.get_f64("prometheus.attention.layer_norm_rms_epsilon", 1e-5));
    h.route_scale = static_cast<float>(f.get_f64("prometheus.expert_weights_scale", 1.0));
    h.sigmoid_gate = f.get_u64("prometheus.expert_gating_func", 2) == 2;
    h.rope_scaling = f.get_str("prometheus.rope.scaling.type", "none");
    h.rope_mscale = h.rope_scaling == "yarn" ? static_cast<float>(f.get_f64("prometheus.rope.scaling.attn_factor", 1.0)) : 1.0f;
    if (!h.hidden || !h.n_layers || !h.n_heads || !h.n_kv_heads || !h.vocab_size)
        throw std::runtime_error("GGUF is missing required prometheus.* hyper-parameters");
    if (h.n_heads % h.n_kv_heads) throw std::runtime_error("head_count must be a multiple of head_count_kv");
    if (h.n_experts && (h.n_experts_used <= 0 || h.n_experts_used > h.n_experts))
        throw std::runtime_error("invalid expert_used_count");
    return h;
}

std::string HParams::summary() const {
    std::ostringstream os;
    os << "vocab=" << vocab_size << " hidden=" << hidden << " layers=" << n_layers << " (dense " << n_dense_layers
       << ") heads=" << n_heads << "/" << n_kv_heads << "x" << head_dim << " experts=" << n_experts << " top"
       << n_experts_used << " shared=" << n_shared_experts << " expert_ffn=" << expert_ffn << " dense_ffn=" << dense_ffn
       << " rope=" << rope_scaling << " mscale=" << rope_mscale << " gate=" << (sigmoid_gate ? "sigmoid" : "softmax")
       << " route_scale=" << route_scale;
    return os.str();
}

// --------------------------------------------------------------------------
// Construction
// --------------------------------------------------------------------------
static KVCacheConfig kv_config(const HParams& hp, const EngineOptions& o) {
    KVCacheConfig c;
    c.n_layers = hp.n_layers;
    c.n_kv_heads = hp.n_kv_heads;
    c.head_dim = hp.head_dim;
    c.page_size = 16;
    c.max_tokens = std::min<int64_t>(o.max_tokens, hp.context_length);
    c.precision = o.kv_precision;
    return c;
}

std::vector<float> Engine::f32(const TensorView& t) const {
    std::vector<float> v(static_cast<size_t>(t.numel()));
    kernels::dequantize_row(t.type, t.data, v.data(), t.numel());
    return v;
}

Engine::Engine(const GGUFFile& file, EngineOptions opts)
    : file_(file), opts_(opts), hp_(HParams::from_gguf(file)), kv_(kv_config(hp_, opts)) {
    tok_embd_ = file.tensor("token_embd.weight");
    output_ = file.tensor("output.weight");
    out_norm_ = f32(file.tensor("output_norm.weight"));
    inv_freq_ = f32(file.tensor("rope_freqs.weight"));
    if (static_cast<int>(inv_freq_.size()) != hp_.head_dim / 2) throw std::runtime_error("rope_freqs has wrong length");

    layers_.resize(static_cast<size_t>(hp_.n_layers));
    for (int i = 0; i < hp_.n_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        Layer& L = layers_[static_cast<size_t>(i)];
        L.attn_norm = f32(file.tensor(p + "attn_norm.weight"));
        L.ffn_norm = f32(file.tensor(p + "ffn_norm.weight"));
        L.wq = file.tensor(p + "attn_q.weight");
        L.wk = file.tensor(p + "attn_k.weight");
        L.wv = file.tensor(p + "attn_v.weight");
        L.wo = file.tensor(p + "attn_output.weight");
        L.moe = file.has_tensor(p + "ffn_gate_inp.weight");
        if (L.moe) {
            L.router = file.tensor(p + "ffn_gate_inp.weight");
            L.router_bias = file.has_tensor(p + "exp_probs_b.bias") ? f32(file.tensor(p + "exp_probs_b.bias"))
                                                                     : std::vector<float>(hp_.n_experts, 0.0f);
            L.gate_exps = file.tensor(p + "ffn_gate_exps.weight");
            L.up_exps = file.tensor(p + "ffn_up_exps.weight");
            L.down_exps = file.tensor(p + "ffn_down_exps.weight");
            if (L.gate_exps.shape.size() != 3 || L.gate_exps.shape[0] != hp_.n_experts)
                throw std::runtime_error(p + "ffn_gate_exps has wrong shape");
            L.has_shared = file.has_tensor(p + "ffn_gate_shexp.weight");
            if (L.has_shared) {
                L.gate_sh = file.tensor(p + "ffn_gate_shexp.weight");
                L.up_sh = file.tensor(p + "ffn_up_shexp.weight");
                L.down_sh = file.tensor(p + "ffn_down_shexp.weight");
            }
        } else {
            L.ffn_gate = file.tensor(p + "ffn_gate.weight");
            L.ffn_up = file.tensor(p + "ffn_up.weight");
            L.ffn_down = file.tensor(p + "ffn_down.weight");
        }
    }
    if (opts_.cuda_experts) {
        if (opts_.expert_cache_bytes == 0) throw std::invalid_argument("cuda_experts requires expert_cache_bytes > 0");
        auto backend = make_cuda_backend();
        if (!backend) throw std::runtime_error("cuda_experts requested but CUDA is unavailable: " + cuda_info().reason);
        cache_ = std::make_unique<ExpertCache>(opts_.expert_cache_bytes, std::move(backend), opts_.cache_admission);
    } else if (opts_.expert_cache_bytes > 0) {
        cache_ = std::make_unique<ExpertCache>(opts_.expert_cache_bytes, std::make_unique<HostStagingBackend>(),
                                               opts_.cache_admission);
    }
}

void Engine::reset() {
    kv_.reset();
    pos_ = 0;
    trace_.clear();
}

void Engine::rollback(int64_t n_tokens) {
    if (n_tokens > pos_) throw std::invalid_argument("rollback beyond current position");
    kv_.truncate(n_tokens);
    pos_ = n_tokens;
    if (static_cast<int64_t>(trace_.size()) > n_tokens) trace_.resize(static_cast<size_t>(n_tokens));
}

// --------------------------------------------------------------------------
// Blocks
// --------------------------------------------------------------------------
void Engine::swiglu(const TensorView& g, const TensorView& u, const TensorView& d, const float* x, float* out) {
    const int64_t inter = g.rows();
    std::vector<float> gv(static_cast<size_t>(inter)), uv(static_cast<size_t>(inter));
    kernels::matvec(g, x, gv.data(), opts_.quantize_activations, opts_.n_threads);
    kernels::matvec(u, x, uv.data(), opts_.quantize_activations, opts_.n_threads);
    kernels::silu_mul_inplace(gv.data(), uv.data(), inter);
    kernels::matvec(d, gv.data(), out, opts_.quantize_activations, opts_.n_threads);
}

void Engine::mlp_dense(const Layer& L, const float* x, float* out) { swiglu(L.ffn_gate, L.ffn_up, L.ffn_down, x, out); }

void Engine::mlp_moe(int layer, const Layer& L, const float* x, float* out, std::vector<int>* trace) {
    const int E = hp_.n_experts, k = hp_.n_experts_used, H = hp_.hidden;
    std::vector<float> logits(static_cast<size_t>(E));
    kernels::matvec(L.router, x, logits.data(), false, 1);  // router is always F32 (exact)
    std::vector<float> scores(logits);
    if (hp_.sigmoid_gate) {
        for (auto& s : scores) s = kernels::sigmoid(s);
    } else {
        kernels::softmax_inplace(scores.data(), E);
    }
    // Select on bias-shifted scores, but weight by the unshifted ones (aux-loss-free).
    std::vector<int> idx(static_cast<size_t>(E));
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) {
        const float sa = scores[a] + L.router_bias[a], sb = scores[b] + L.router_bias[b];
        return sa > sb || (sa == sb && a < b);
    });
    float denom = 0.0f;
    for (int j = 0; j < k; ++j) denom += scores[static_cast<size_t>(idx[j])];
    denom = std::max(denom, 1e-20f);

    std::fill(out, out + H, 0.0f);
    std::vector<float> y(static_cast<size_t>(H));
    for (int j = 0; j < k; ++j) {
        const int e = idx[static_cast<size_t>(j)];
        if (trace) trace->push_back(e);
        const float gate = scores[static_cast<size_t>(e)] / denom * hp_.route_scale;
        ExpertSlices host{L.gate_exps.expert(e), L.up_exps.expert(e), L.down_exps.expert(e)};
        ExpertSlices w = cache_ ? cache_->acquire(layer, e, host) : host;
        const bool on_device = cache_ && !cache_->backend().host_accessible() && w.gate.data != host.gate.data;
        if (on_device) {
            cuda_swiglu(w, x, y.data());  // weights resident in VRAM
        } else {
            swiglu(w.gate, w.up, w.down, x, y.data());
        }
        for (int i = 0; i < H; ++i) out[i] += gate * y[static_cast<size_t>(i)];
    }
    if (L.has_shared) {
        swiglu(L.gate_sh, L.up_sh, L.down_sh, x, y.data());
        for (int i = 0; i < H; ++i) out[i] += y[static_cast<size_t>(i)];
    }
}

// --------------------------------------------------------------------------
// Forward
// --------------------------------------------------------------------------
std::vector<float> Engine::forward(int token) {
    if (token < 0 || token >= hp_.vocab_size) throw std::out_of_range("token id out of range");
    const int H = hp_.hidden, hd = hp_.head_dim;
    const int qdim = hp_.n_heads * hd, kvdim = hp_.n_kv_heads * hd;
    std::vector<float> x(static_cast<size_t>(H)), h(static_cast<size_t>(H)), tmp(static_cast<size_t>(H));
    kernels::dequantize_row(tok_embd_.type, tok_embd_.row(token), x.data(), H);

    std::vector<float> q(static_cast<size_t>(qdim)), k(static_cast<size_t>(kvdim)), v(static_cast<size_t>(kvdim));
    std::vector<float> att(static_cast<size_t>(qdim));
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::vector<int> trace;

    for (int l = 0; l < hp_.n_layers; ++l) {
        const Layer& L = layers_[static_cast<size_t>(l)];
        kernels::rmsnorm(x.data(), L.attn_norm.data(), h.data(), H, hp_.rms_eps);
        kernels::matvec(L.wq, h.data(), q.data(), opts_.quantize_activations, opts_.n_threads);
        kernels::matvec(L.wk, h.data(), k.data(), opts_.quantize_activations, opts_.n_threads);
        kernels::matvec(L.wv, h.data(), v.data(), opts_.quantize_activations, opts_.n_threads);
        for (int hh = 0; hh < hp_.n_heads; ++hh)
            kernels::rope_inplace(q.data() + hh * hd, hd, pos_, inv_freq_.data(), hp_.rope_mscale);
        for (int hh = 0; hh < hp_.n_kv_heads; ++hh)
            kernels::rope_inplace(k.data() + hh * hd, hd, pos_, inv_freq_.data(), hp_.rope_mscale);
        kv_.append(l, k.data(), v.data());
        kv_.attention(l, q.data(), att.data(), hp_.n_heads, scale);
        kernels::matvec(L.wo, att.data(), tmp.data(), opts_.quantize_activations, opts_.n_threads);
        for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];

        kernels::rmsnorm(x.data(), L.ffn_norm.data(), h.data(), H, hp_.rms_eps);
        if (L.moe) {
            mlp_moe(l, L, h.data(), tmp.data(), opts_.record_routing ? &trace : nullptr);
        } else {
            mlp_dense(L, h.data(), tmp.data());
        }
        for (int i = 0; i < H; ++i) x[static_cast<size_t>(i)] += tmp[static_cast<size_t>(i)];
    }
    kernels::rmsnorm(x.data(), out_norm_.data(), h.data(), H, hp_.rms_eps);
    std::vector<float> logits(static_cast<size_t>(hp_.vocab_size));
    kernels::matvec(output_, h.data(), logits.data(), opts_.quantize_activations, opts_.n_threads);
    ++pos_;
    if (opts_.record_routing) trace_.push_back(std::move(trace));
    return logits;
}

std::vector<float> Engine::prefill(const std::vector<int>& tokens) {
    if (tokens.empty()) throw std::invalid_argument("prefill needs at least one token");
    std::vector<float> logits;
    for (int t : tokens) logits = forward(t);
    return logits;
}

int Engine::greedy_next(const std::vector<float>& logits) const {
    return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

// --------------------------------------------------------------------------
// Synthetic model
// --------------------------------------------------------------------------
void write_synthetic_model(const std::string& path, const SyntheticModelSpec& s) {
    uint64_t state = s.seed * 6364136223846793005ull + 1442695040888963407ull;
    auto uniform = [&]() {  // PCG-style LCG, deterministic across compilers
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<float>((state >> 40) & 0xFFFFFF) / static_cast<float>(0xFFFFFF) * 2.0f - 1.0f;
    };
    auto rnd = [&](std::vector<int64_t> shape, float scale, GGMLType t) {
        SyntheticTensor st{"", shape, t, {}};
        int64_t n = 1;
        for (auto d : shape) n *= d;
        st.values.resize(static_cast<size_t>(n));
        for (auto& v : st.values) v = uniform() * scale;
        return st;
    };
    auto ones = [&](int64_t n) {
        SyntheticTensor st{"", {n}, GGMLType::F32, std::vector<float>(static_cast<size_t>(n), 1.0f)};
        return st;
    };
    std::vector<SyntheticTensor> ts;
    auto add = [&](const std::string& name, SyntheticTensor t) {
        t.name = name;
        ts.push_back(std::move(t));
    };
    const GGMLType w = s.weight_type;
    const float sc = 0.08f;
    add("token_embd.weight", rnd({s.vocab, s.hidden}, 0.5f, w));
    add("output_norm.weight", ones(s.hidden));
    add("output.weight", rnd({s.vocab, s.hidden}, sc, w));
    SyntheticTensor freqs{"", {s.head_dim / 2}, GGMLType::F32, {}};
    for (int i = 0; i < s.head_dim / 2; ++i)
        freqs.values.push_back(1.0f / std::pow(10000.0f, (2.0f * i) / static_cast<float>(s.head_dim)));
    add("rope_freqs.weight", freqs);
    for (int l = 0; l < s.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", ones(s.hidden));
        add(p + "ffn_norm.weight", ones(s.hidden));
        add(p + "attn_q.weight", rnd({s.heads * s.head_dim, s.hidden}, sc, w));
        add(p + "attn_k.weight", rnd({s.kv_heads * s.head_dim, s.hidden}, sc, w));
        add(p + "attn_v.weight", rnd({s.kv_heads * s.head_dim, s.hidden}, sc, w));
        add(p + "attn_output.weight", rnd({s.hidden, s.heads * s.head_dim}, sc, w));
        if (l < s.dense_layers) {
            add(p + "ffn_gate.weight", rnd({s.dense_ffn, s.hidden}, sc, w));
            add(p + "ffn_up.weight", rnd({s.dense_ffn, s.hidden}, sc, w));
            add(p + "ffn_down.weight", rnd({s.hidden, s.dense_ffn}, sc, w));
        } else {
            add(p + "ffn_gate_inp.weight", rnd({s.experts, s.hidden}, 0.5f, GGMLType::F32));
            SyntheticTensor bias{"", {s.experts}, GGMLType::F32, std::vector<float>(static_cast<size_t>(s.experts), 0.0f)};
            add(p + "exp_probs_b.bias", bias);
            add(p + "ffn_gate_exps.weight", rnd({s.experts, s.expert_ffn, s.hidden}, sc, w));
            add(p + "ffn_up_exps.weight", rnd({s.experts, s.expert_ffn, s.hidden}, sc, w));
            add(p + "ffn_down_exps.weight", rnd({s.experts, s.hidden, s.expert_ffn}, sc, w));
            if (s.shared > 0) {
                add(p + "ffn_gate_shexp.weight", rnd({s.shared * s.expert_ffn, s.hidden}, sc, w));
                add(p + "ffn_up_shexp.weight", rnd({s.shared * s.expert_ffn, s.hidden}, sc, w));
                add(p + "ffn_down_shexp.weight", rnd({s.hidden, s.shared * s.expert_ffn}, sc, w));
            }
        }
    }
    std::map<std::string, uint32_t> u32 = {
        {"prometheus.vocab_size", static_cast<uint32_t>(s.vocab)},
        {"prometheus.embedding_length", static_cast<uint32_t>(s.hidden)},
        {"prometheus.block_count", static_cast<uint32_t>(s.layers)},
        {"prometheus.leading_dense_block_count", static_cast<uint32_t>(s.dense_layers)},
        {"prometheus.attention.head_count", static_cast<uint32_t>(s.heads)},
        {"prometheus.attention.head_count_kv", static_cast<uint32_t>(s.kv_heads)},
        {"prometheus.attention.key_length", static_cast<uint32_t>(s.head_dim)},
        {"prometheus.expert_count", static_cast<uint32_t>(s.experts)},
        {"prometheus.expert_used_count", static_cast<uint32_t>(s.experts_used)},
        {"prometheus.expert_shared_count", static_cast<uint32_t>(s.shared)},
        {"prometheus.expert_feed_forward_length", static_cast<uint32_t>(s.expert_ffn)},
        {"prometheus.feed_forward_length", static_cast<uint32_t>(s.dense_ffn)},
        {"prometheus.context_length", 2048u},
        {"prometheus.expert_gating_func", 2u},
    };
    std::map<std::string, std::string> str = {{"general.architecture", "prometheus"},
                                              {"general.name", "prometheus-synthetic"},
                                              {"prometheus.rope.scaling.type", "none"}};
    write_synthetic_gguf(path, str, u32, ts);
}

}  // namespace prometheus
