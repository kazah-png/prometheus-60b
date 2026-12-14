// Tiered expert residency: always-resident "hot" weights + an LRU expert cache.
//
// Tier 0 (device / fast memory): attention, norms, embeddings, routers, shared
//   experts and the LRU cache of routed experts.
// Tier 1 (host / mmap):          every routed expert, streamed on demand.
//
// The cache is backend-agnostic.  `HostStagingBackend` (always available)
// copies into a separately allocated arena, which is exactly the data movement
// a CUDA backend performs with cudaMemcpyAsync from pinned host memory, so hit
// rates and bytes-moved measured on a CPU-only build transfer to GPU builds.
// The CUDA backend (runtime_cpp/src/cuda_backend.cpp) loads the driver and
// NVRTC at run time, so it is always compiled and simply reports unavailable
// on hosts without an NVIDIA driver.
#pragma once

#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_loader.hpp"
#include "tensor.hpp"

namespace prometheus {

struct ExpertSlices {
    TensorView gate;  // [m, H]
    TensorView up;    // [m, H]
    TensorView down;  // [H, m]
    size_t bytes() const { return gate.nbytes + up.nbytes + down.nbytes; }
};

class MemoryBackend {
public:
    virtual ~MemoryBackend() = default;
    virtual std::string name() const = 0;
    virtual uint8_t* allocate(size_t bytes) = 0;
    virtual void release(uint8_t* p, size_t bytes) = 0;
    virtual void upload(uint8_t* dst, const uint8_t* src, size_t bytes) = 0;
    // True when the returned pointers are directly readable by CPU kernels.
    virtual bool host_accessible() const = 0;
};

class HostStagingBackend final : public MemoryBackend {
public:
    std::string name() const override { return "host-staging"; }
    uint8_t* allocate(size_t bytes) override;
    void release(uint8_t* p, size_t bytes) override;
    void upload(uint8_t* dst, const uint8_t* src, size_t bytes) override;
    bool host_accessible() const override { return true; }
};

// Returns nullptr when no usable CUDA driver/NVRTC/device is present.
std::unique_ptr<MemoryBackend> make_cuda_backend();

// When a missed expert is copied into the cache.
//   Always      : every miss uploads (classic LRU).
//   SecondTouch : the first miss of an expert only records its key in a
//                 bounded "ghost" list and is served from host memory (the
//                 engine then runs it on the CPU); a second miss while the key
//                 is still in the ghost list admits it.  One-off experts can
//                 no longer evict experts that are actually being reused, and
//                 PCIe traffic is spent only on experts with temporal locality.
enum class Admission { Always, SecondTouch };

struct OffloadStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t bypasses = 0;  // expert larger than the whole budget -> served from host
    uint64_t deferred = 0;  // first-touch misses served from host (SecondTouch admission)
    uint64_t bytes_uploaded = 0;
    double hit_rate() const {
        const uint64_t n = hits + misses;
        return n ? static_cast<double>(hits) / static_cast<double>(n) : 0.0;
    }
};

class ExpertCache {
public:
    // ghost_capacity = number of remembered first-touch keys; 0 = automatic
    // (twice the number of experts that fit in the budget, plus 16).
    ExpertCache(size_t budget_bytes, std::unique_ptr<MemoryBackend> backend,
                Admission admission = Admission::Always, size_t ghost_capacity = 0);
    ~ExpertCache();
    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;

    // Device-resident views of (layer, expert); uploads on a miss, evicting LRU entries.
    ExpertSlices acquire(int layer, int expert, const ExpertSlices& host);
    bool contains(int layer, int expert) const;

    const OffloadStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }
    size_t budget() const { return budget_; }
    size_t used_bytes() const { return used_; }
    size_t resident() const { return map_.size(); }
    Admission admission() const { return admission_; }
    size_t ghost_size() const { return ghost_map_.size(); }
    const MemoryBackend& backend() const { return *backend_; }

private:
    struct Entry {
        uint64_t key;
        uint8_t* buffer;
        size_t bytes;
        ExpertSlices views;
    };
    static uint64_t key_of(int layer, int expert) {
        return (static_cast<uint64_t>(static_cast<uint32_t>(layer)) << 32) | static_cast<uint32_t>(expert);
    }
    void evict_one();
    // Returns true (and forgets the key) if `key` was seen recently; otherwise
    // remembers it, evicting the oldest ghost when over capacity.
    bool ghost_touch(uint64_t key, size_t expert_bytes);

    size_t budget_;
    size_t used_ = 0;
    std::unique_ptr<MemoryBackend> backend_;
    Admission admission_;
    size_t ghost_capacity_;
    std::list<Entry> lru_;  // front = most recently used
    std::unordered_map<uint64_t, std::list<Entry>::iterator> map_;
    std::list<uint64_t> ghost_;  // front = most recently seen first-touch key
    std::unordered_map<uint64_t, std::list<uint64_t>::iterator> ghost_map_;
    OffloadStats stats_;
};

struct ResidencyPlan {
    size_t vram_budget = 0;
    size_t kv_cache_bytes = 0;
    size_t reserve_bytes = 0;
    size_t resident_bytes = 0;       // attention, norms, embeddings, routers, shared experts
    size_t routed_expert_bytes = 0;  // all routed experts (host tier)
    size_t expert_bytes_max = 0;     // largest single expert (gate+up+down)
    size_t n_routed_experts = 0;     // layers * experts
    size_t cache_budget = 0;         // VRAM left for the LRU expert cache
    size_t experts_cacheable = 0;
    bool resident_fits = false;
    std::vector<std::string> resident_tensors;
    std::string summary() const;
};

// Classify every tensor of a GGUF file into tiers for a given VRAM budget.
ResidencyPlan plan_residency(const GGUFFile& f, size_t vram_bytes, size_t kv_cache_bytes,
                             size_t reserve_bytes = 512ull << 20);

// Host views of expert `e` in layer `layer` (mmap-backed, zero-copy).
ExpertSlices host_expert(const GGUFFile& f, int layer, int expert);

}  // namespace prometheus
