// Paged, optionally Q8_0-quantised KV cache (single decoding stream).
//
// Physical memory is a pool of pages; each page stores `page_size` tokens of
// K and V for *every* layer, so one block-table entry serves all layers.  With
// Q8_0 rows (34 bytes per 32 values) the 60B model's cache costs
//   48 layers * 2 * 8 kv_heads * 128 * 34/32 B = 104,448 B/token  (~25.5 GiB @ 256k)
// versus 196,608 B/token for f16 — the difference between fitting a 262k
// context in 32 GB of host RAM or not.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tensor.hpp"

namespace prometheus {

enum class KVPrecision { F32, Q8_0 };
const char* kv_precision_name(KVPrecision p);

struct KVCacheConfig {
    int n_layers = 1;
    int n_kv_heads = 1;
    int head_dim = 32;
    int page_size = 16;
    int64_t max_tokens = 4096;
    KVPrecision precision = KVPrecision::Q8_0;
};

class PagedKVCache {
public:
    explicit PagedKVCache(const KVCacheConfig& cfg);

    // Store K/V rows (length n_kv_heads*head_dim) for the next position of `layer`.
    void append(int layer, const float* k, const float* v);
    // Causal attention of one query token (n_heads*head_dim) against everything
    // cached for `layer`; writes n_heads*head_dim outputs.
    void attention(int layer, const float* q, float* out, int n_heads, float scale) const;

    int64_t length() const { return lengths_.empty() ? 0 : lengths_[0]; }
    int64_t layer_length(int layer) const { return lengths_.at(static_cast<size_t>(layer)); }
    // Drop everything after `n` tokens (agent rollback / speculative rejection).
    void truncate(int64_t n);
    void reset() { truncate(0); }

    size_t row_bytes() const { return row_bytes_; }
    size_t bytes_per_token() const { return row_bytes_ * 2 * static_cast<size_t>(cfg_.n_layers); }
    size_t pool_bytes() const { return pool_.size(); }
    size_t pages_in_use() const { return block_table_.size(); }
    size_t pages_free() const { return free_pages_.size(); }
    const KVCacheConfig& config() const { return cfg_; }

    // Dequantised K or V row (for tests / debugging).
    std::vector<float> read_row(int layer, int64_t pos, bool value) const;

private:
    uint8_t* slot(int64_t page, int layer, int64_t offset_in_page, bool value);
    const uint8_t* slot(int64_t page, int layer, int64_t offset_in_page, bool value) const;
    void write_row(uint8_t* dst, const float* src) const;

    KVCacheConfig cfg_;
    int kv_dim_;
    size_t row_bytes_;
    size_t page_bytes_;
    int64_t n_pages_;
    std::vector<uint8_t> pool_;
    std::vector<int64_t> free_pages_;
    std::vector<int64_t> block_table_;  // logical page -> physical page
    std::vector<int64_t> lengths_;      // per layer
};

}  // namespace prometheus
