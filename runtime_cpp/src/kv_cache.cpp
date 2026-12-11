#include "kv_cache.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace prometheus {

const char* kv_precision_name(KVPrecision p) { return p == KVPrecision::F32 ? "f32" : "q8_0"; }

PagedKVCache::PagedKVCache(const KVCacheConfig& cfg) : cfg_(cfg) {
    if (cfg.n_layers <= 0 || cfg.n_kv_heads <= 0 || cfg.page_size <= 0 || cfg.max_tokens <= 0)
        throw std::invalid_argument("invalid KV cache config");
    if (cfg.precision == KVPrecision::Q8_0 && cfg.head_dim % QK)
        throw std::invalid_argument("Q8_0 KV cache needs head_dim % 32 == 0");
    kv_dim_ = cfg.n_kv_heads * cfg.head_dim;
    row_bytes_ = cfg.precision == KVPrecision::F32 ? static_cast<size_t>(kv_dim_) * 4
                                                   : type_nbytes(GGMLType::Q8_0, kv_dim_);
    // page = [layer][K|V][page_size rows]
    page_bytes_ = row_bytes_ * 2 * static_cast<size_t>(cfg.page_size) * static_cast<size_t>(cfg.n_layers);
    n_pages_ = (cfg.max_tokens + cfg.page_size - 1) / cfg.page_size;
    pool_.assign(page_bytes_ * static_cast<size_t>(n_pages_), 0);
    free_pages_.reserve(static_cast<size_t>(n_pages_));
    // Hand out pages in ascending order (pop_back) for cache-friendly prefixes.
    for (int64_t p = n_pages_ - 1; p >= 0; --p) free_pages_.push_back(p);
    lengths_.assign(static_cast<size_t>(cfg.n_layers), 0);
}

uint8_t* PagedKVCache::slot(int64_t page, int layer, int64_t off, bool value) {
    return const_cast<uint8_t*>(static_cast<const PagedKVCache*>(this)->slot(page, layer, off, value));
}

const uint8_t* PagedKVCache::slot(int64_t page, int layer, int64_t off, bool value) const {
    const size_t layer_stride = row_bytes_ * 2 * static_cast<size_t>(cfg_.page_size);
    const size_t base = static_cast<size_t>(page) * page_bytes_ + static_cast<size_t>(layer) * layer_stride +
                        (value ? row_bytes_ * static_cast<size_t>(cfg_.page_size) : 0);
    return pool_.data() + base + static_cast<size_t>(off) * row_bytes_;
}

void PagedKVCache::write_row(uint8_t* dst, const float* src) const {
    if (cfg_.precision == KVPrecision::F32) {
        std::memcpy(dst, src, row_bytes_);
    } else {
        kernels::quantize_row_q8_0(src, reinterpret_cast<BlockQ8_0*>(dst), kv_dim_);
    }
}

void PagedKVCache::append(int layer, const float* k, const float* v) {
    if (layer < 0 || layer >= cfg_.n_layers) throw std::out_of_range("KV layer out of range");
    const int64_t pos = lengths_[static_cast<size_t>(layer)];
    if (pos >= cfg_.max_tokens) throw std::runtime_error("KV cache full (max_tokens reached)");
    const int64_t logical = pos / cfg_.page_size;
    if (logical >= static_cast<int64_t>(block_table_.size())) {
        if (free_pages_.empty()) throw std::runtime_error("KV cache out of pages");
        block_table_.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    const int64_t page = block_table_[static_cast<size_t>(logical)];
    const int64_t off = pos % cfg_.page_size;
    write_row(slot(page, layer, off, false), k);
    write_row(slot(page, layer, off, true), v);
    lengths_[static_cast<size_t>(layer)] = pos + 1;
}

void PagedKVCache::attention(int layer, const float* q, float* out, int n_heads, float scale) const {
    const int64_t n = lengths_.at(static_cast<size_t>(layer));
    const int hd = cfg_.head_dim;
    if (n_heads % cfg_.n_kv_heads) throw std::invalid_argument("n_heads must be a multiple of n_kv_heads");
    const int group = n_heads / cfg_.n_kv_heads;
    std::vector<float> scores(static_cast<size_t>(std::max<int64_t>(n, 1)));
    std::vector<float> vrow(static_cast<size_t>(hd));
    for (int h = 0; h < n_heads; ++h) {
        const int kvh = h / group;
        const float* qh = q + static_cast<size_t>(h) * hd;
        for (int64_t t = 0; t < n; ++t) {
            const int64_t page = block_table_[static_cast<size_t>(t / cfg_.page_size)];
            const uint8_t* kr = slot(page, layer, t % cfg_.page_size, false);
            float s;
            if (cfg_.precision == KVPrecision::F32) {
                s = kernels::dot_f32(reinterpret_cast<const float*>(kr) + kvh * hd, qh, hd);
            } else {
                const auto* blocks = reinterpret_cast<const BlockQ8_0*>(kr) + (kvh * hd) / QK;
                s = kernels::dot_q8_0_f32(blocks, qh, hd);
            }
            scores[static_cast<size_t>(t)] = s * scale;
        }
        kernels::softmax_inplace(scores.data(), n);
        float* oh = out + static_cast<size_t>(h) * hd;
        std::fill(oh, oh + hd, 0.0f);
        for (int64_t t = 0; t < n; ++t) {
            const int64_t page = block_table_[static_cast<size_t>(t / cfg_.page_size)];
            const uint8_t* vr = slot(page, layer, t % cfg_.page_size, true);
            const float p = scores[static_cast<size_t>(t)];
            if (cfg_.precision == KVPrecision::F32) {
                const float* v = reinterpret_cast<const float*>(vr) + kvh * hd;
                for (int i = 0; i < hd; ++i) oh[i] += p * v[i];
            } else {
                const auto* blocks = reinterpret_cast<const BlockQ8_0*>(vr) + (kvh * hd) / QK;
                kernels::dequantize_row(GGMLType::Q8_0, reinterpret_cast<const uint8_t*>(blocks), vrow.data(), hd);
                for (int i = 0; i < hd; ++i) oh[i] += p * vrow[static_cast<size_t>(i)];
            }
        }
    }
}

void PagedKVCache::truncate(int64_t n) {
    if (n < 0) throw std::invalid_argument("truncate: negative length");
    for (auto& len : lengths_) len = std::min(len, n);
    const int64_t keep_pages = (n + cfg_.page_size - 1) / cfg_.page_size;
    while (static_cast<int64_t>(block_table_.size()) > keep_pages) {
        free_pages_.push_back(block_table_.back());
        block_table_.pop_back();
    }
}

std::vector<float> PagedKVCache::read_row(int layer, int64_t pos, bool value) const {
    if (pos >= lengths_.at(static_cast<size_t>(layer))) throw std::out_of_range("read_row past length");
    const int64_t page = block_table_[static_cast<size_t>(pos / cfg_.page_size)];
    const uint8_t* r = slot(page, layer, pos % cfg_.page_size, value);
    std::vector<float> out(static_cast<size_t>(kv_dim_));
    kernels::dequantize_row(cfg_.precision == KVPrecision::F32 ? GGMLType::F32 : GGMLType::Q8_0, r, out.data(),
                            kv_dim_);
    return out;
}

}  // namespace prometheus
