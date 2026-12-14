#include "moe_offload.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <new>
#include <sstream>
#include <stdexcept>

namespace prometheus {

// --------------------------------------------------------------------------
// Host staging backend
// --------------------------------------------------------------------------
uint8_t* HostStagingBackend::allocate(size_t bytes) {
    // 64-byte alignment: cache-line and AVX-512 friendly.
    return static_cast<uint8_t*>(::operator new(bytes, std::align_val_t(64)));
}
void HostStagingBackend::release(uint8_t* p, size_t) { ::operator delete(p, std::align_val_t(64)); }
void HostStagingBackend::upload(uint8_t* dst, const uint8_t* src, size_t bytes) { std::memcpy(dst, src, bytes); }

// --------------------------------------------------------------------------
// LRU expert cache
// --------------------------------------------------------------------------
ExpertCache::ExpertCache(size_t budget_bytes, std::unique_ptr<MemoryBackend> backend, Admission admission,
                         size_t ghost_capacity)
    : budget_(budget_bytes), backend_(std::move(backend)), admission_(admission), ghost_capacity_(ghost_capacity) {
    if (!backend_) backend_ = std::make_unique<HostStagingBackend>();
}

ExpertCache::~ExpertCache() {
    for (auto& e : lru_) backend_->release(e.buffer, e.bytes);
}

bool ExpertCache::contains(int layer, int expert) const { return map_.count(key_of(layer, expert)) != 0; }

void ExpertCache::evict_one() {
    Entry& victim = lru_.back();
    used_ -= victim.bytes;
    backend_->release(victim.buffer, victim.bytes);
    map_.erase(victim.key);
    lru_.pop_back();
    ++stats_.evictions;
}

bool ExpertCache::ghost_touch(uint64_t key, size_t expert_bytes) {
    auto it = ghost_map_.find(key);
    if (it != ghost_map_.end()) {
        ghost_.erase(it->second);
        ghost_map_.erase(it);
        return true;
    }
    if (ghost_capacity_ == 0) ghost_capacity_ = 2 * std::max<size_t>(1, budget_ / std::max<size_t>(1, expert_bytes)) + 16;
    ghost_.push_front(key);
    ghost_map_[key] = ghost_.begin();
    while (ghost_map_.size() > ghost_capacity_) {
        ghost_map_.erase(ghost_.back());
        ghost_.pop_back();
    }
    return false;
}

ExpertSlices ExpertCache::acquire(int layer, int expert, const ExpertSlices& host) {
    const uint64_t key = key_of(layer, expert);
    auto it = map_.find(key);
    if (it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);  // move to MRU position, O(1)
        ++stats_.hits;
        return it->second->views;
    }
    ++stats_.misses;
    const size_t need = host.bytes();
    if (need > budget_) {
        ++stats_.bypasses;  // cache disabled or expert too large: stream from host
        return host;
    }
    if (admission_ == Admission::SecondTouch && !ghost_touch(key, need)) {
        ++stats_.deferred;  // first touch: serve from host, remember the key only
        return host;
    }
    while (used_ + need > budget_ && !lru_.empty()) evict_one();

    uint8_t* buf = backend_->allocate(need);
    size_t off = 0;
    auto place = [&](const TensorView& src) {
        backend_->upload(buf + off, src.data, src.nbytes);
        TensorView v = src;
        v.data = buf + off;
        off += src.nbytes;
        return v;
    };
    Entry e{key, buf, need, {}};
    e.views.gate = place(host.gate);
    e.views.up = place(host.up);
    e.views.down = place(host.down);
    stats_.bytes_uploaded += need;
    used_ += need;
    lru_.push_front(std::move(e));
    map_[key] = lru_.begin();
    // With a device backend these views hold device pointers; callers must check
    // backend().host_accessible() and dispatch to the GPU kernels (see Engine).
    return lru_.front().views;
}

// --------------------------------------------------------------------------
// Residency planning
// --------------------------------------------------------------------------
static bool is_routed_expert(const std::string& name) { return name.find("_exps.") != std::string::npos; }

ExpertSlices host_expert(const GGUFFile& f, int layer, int expert) {
    const std::string p = "blk." + std::to_string(layer) + ".";
    return {f.tensor(p + "ffn_gate_exps.weight").expert(expert), f.tensor(p + "ffn_up_exps.weight").expert(expert),
            f.tensor(p + "ffn_down_exps.weight").expert(expert)};
}

ResidencyPlan plan_residency(const GGUFFile& f, size_t vram_bytes, size_t kv_cache_bytes, size_t reserve_bytes) {
    ResidencyPlan plan;
    plan.vram_budget = vram_bytes;
    plan.kv_cache_bytes = kv_cache_bytes;
    plan.reserve_bytes = reserve_bytes;
    std::map<int, size_t> per_layer_expert_bytes;
    std::map<int, int64_t> per_layer_experts;
    for (const auto& name : f.tensor_order()) {
        const TensorView& t = f.tensor(name);
        if (is_routed_expert(name)) {
            plan.routed_expert_bytes += t.nbytes;
            const int layer = std::stoi(name.substr(4, name.find('.', 4) - 4));
            per_layer_expert_bytes[layer] += t.nbytes;
            per_layer_experts[layer] = t.shape.front();
        } else {
            plan.resident_bytes += t.nbytes;
            plan.resident_tensors.push_back(name);
        }
    }
    for (auto& [layer, bytes] : per_layer_expert_bytes) {
        const auto n = static_cast<size_t>(per_layer_experts[layer]);
        plan.n_routed_experts += n;
        plan.expert_bytes_max = std::max(plan.expert_bytes_max, n ? bytes / n : 0);
    }
    const size_t fixed = plan.resident_bytes + kv_cache_bytes + reserve_bytes;
    plan.resident_fits = fixed <= vram_bytes;
    plan.cache_budget = plan.resident_fits ? vram_bytes - fixed : 0;
    plan.experts_cacheable = plan.expert_bytes_max ? plan.cache_budget / plan.expert_bytes_max : 0;
    plan.experts_cacheable = std::min(plan.experts_cacheable, plan.n_routed_experts);
    return plan;
}

std::string ResidencyPlan::summary() const {
    auto mib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "VRAM budget        : " << mib(vram_budget) << " MiB\n"
       << "  resident weights : " << mib(resident_bytes) << " MiB (" << resident_tensors.size() << " tensors)\n"
       << "  KV cache         : " << mib(kv_cache_bytes) << " MiB\n"
       << "  reserve          : " << mib(reserve_bytes) << " MiB\n"
       << "  expert LRU cache : " << mib(cache_budget) << " MiB -> " << experts_cacheable << " / "
       << n_routed_experts << " routed experts ("
       << (n_routed_experts ? 100.0 * static_cast<double>(experts_cacheable) / static_cast<double>(n_routed_experts) : 0.0)
       << "%)\n"
       << "host tier (experts): " << mib(routed_expert_bytes) << " MiB\n"
       << "resident set fits : " << (resident_fits ? "yes" : "NO") << "\n";
    return os.str();
}

}  // namespace prometheus
