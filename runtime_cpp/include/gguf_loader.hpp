// Zero-copy GGUF v3 reader.
//
// The file is memory-mapped read-only (CreateFileMapping/MapViewOfFile on Windows,
// mmap on POSIX).  Tensor descriptors are parsed from the header and every
// TensorView points straight into the mapping, so "loading" a 32 GiB Q4_0 model
// costs page-table entries, not RAM; pages are faulted in on first touch.
// Input must be a nonempty regular file with a representable mapping size.
// The caller must keep the backing file stable for the mapping's lifetime.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "tensor.hpp"

namespace prometheus {

class MappedFile {
public:
    explicit MappedFile(const std::string& path);
    ~MappedFile();
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
#if defined(_WIN32)
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
};

enum class GGUFValueType : uint32_t {
    UINT8 = 0, INT8 = 1, UINT16 = 2, INT16 = 3, UINT32 = 4, INT32 = 5, FLOAT32 = 6,
    BOOL = 7, STRING = 8, ARRAY = 9, UINT64 = 10, INT64 = 11, FLOAT64 = 12,
};

// Quoted, ASCII-only diagnostic rendering of arbitrary serialized bytes.
std::string quote_gguf_text(const std::string& value);

struct GGUFValue {
    GGUFValueType type = GGUFValueType::UINT32;
    std::variant<uint64_t, int64_t, double, bool, std::string, std::vector<GGUFValue>> v;

    uint64_t as_u64() const;
    int64_t as_i64() const;
    double as_f64() const;
    const std::string& as_str() const;
    const std::vector<GGUFValue>& as_array() const;
    // Human-readable, locale-independent values; finite stored floats round-trip.
    // max_items bounds displayed children of each array, at every depth.
    // An omission marker reports the array's full size, not a byte budget.
    std::string to_string(size_t max_items = 8) const;
};

class GGUFFile {
public:
    explicit GGUFFile(const std::string& path);

    uint32_t version() const { return version_; }
    size_t data_offset() const { return data_offset_; }
    size_t alignment() const { return alignment_; }
    size_t file_size() const { return file_->size(); }
    const std::string& path() const { return file_->path(); }

    const std::map<std::string, GGUFValue>& metadata() const { return metadata_; }
    const std::vector<std::string>& tensor_order() const { return order_; }
    const std::map<std::string, TensorView>& tensors() const { return tensors_; }

    bool has(const std::string& key) const { return metadata_.count(key) != 0; }
    bool has_tensor(const std::string& name) const { return tensors_.count(name) != 0; }
    const GGUFValue& get(const std::string& key) const;
    uint64_t get_u64(const std::string& key, uint64_t fallback) const;
    double get_f64(const std::string& key, double fallback) const;
    std::string get_str(const std::string& key, const std::string& fallback) const;
    const TensorView& tensor(const std::string& name) const;

    // Bytes of all tensor data, broken down by ggml type.
    std::map<std::string, size_t> bytes_by_type() const;

private:
    std::unique_ptr<MappedFile> file_;
    uint32_t version_ = 0;
    size_t alignment_ = 32;
    size_t data_offset_ = 0;
    std::map<std::string, GGUFValue> metadata_;
    std::map<std::string, TensorView> tensors_;
    std::vector<std::string> order_;
};

// Minimal writer used by `prometheus-run selftest` to fabricate a synthetic GGUF
// file without Python, so the header path can be verified on any build machine.
struct SyntheticTensor {
    std::string name;
    std::vector<int64_t> shape;  // numpy order
    GGMLType type;
    std::vector<float> values;   // quantised on write when type is Q8_0/Q4_0
};
void write_synthetic_gguf(const std::string& path, const std::map<std::string, std::string>& str_meta,
                          const std::map<std::string, uint32_t>& u32_meta,
                          const std::vector<SyntheticTensor>& tensors);

}  // namespace prometheus
