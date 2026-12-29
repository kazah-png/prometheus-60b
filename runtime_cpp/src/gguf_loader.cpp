#include "gguf_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace prometheus {

// --------------------------------------------------------------------------
// MappedFile
// --------------------------------------------------------------------------
MappedFile::MappedFile(const std::string& path) : path_(path) {
    // Both OS path APIs consume NUL-terminated strings. Do not silently
    // map a different file than the byte string supplied by the caller.
    if (path.find('\0') != std::string::npos)
        throw std::runtime_error("NUL in GGUF file path");
#if defined(_WIN32)
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (f == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
    BY_HANDLE_FILE_INFORMATION info;
    if (GetFileType(f) != FILE_TYPE_DISK || !GetFileInformationByHandle(f, &info) ||
        (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) {
        CloseHandle(f);
        throw std::runtime_error("not a regular file " + path);
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        throw std::runtime_error("cannot stat " + path);
    }
    if (sz.QuadPart == 0) {
        CloseHandle(f);
        throw std::runtime_error("empty file " + path);
    }
    if (sz.QuadPart < 0 ||
        static_cast<uint64_t>(sz.QuadPart) > std::numeric_limits<size_t>::max()) {
        CloseHandle(f);
        throw std::runtime_error("file size not representable " + path);
    }
    size_ = static_cast<size_t>(sz.QuadPart);
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) {
        CloseHandle(f);
        throw std::runtime_error("CreateFileMapping failed for " + path);
    }
    void* p = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!p) {
        CloseHandle(m);
        CloseHandle(f);
        throw std::runtime_error("MapViewOfFile failed for " + path);
    }
    file_ = f;
    mapping_ = m;
    data_ = static_cast<const uint8_t*>(p);
#else
    // A FIFO can block during a plain read-only open, before we have a
    // chance to inspect its type. Nonblocking open has no effect on a
    // regular-file mapping; validate the opened descriptor itself.
    fd_ = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) throw std::runtime_error("cannot open " + path);
    struct stat st {};
    if (fstat(fd_, &st) != 0) {
        ::close(fd_);
        throw std::runtime_error("cannot stat " + path);
    }
    if (!S_ISREG(st.st_mode)) {
        ::close(fd_);
        throw std::runtime_error("not a regular file " + path);
    }
    if (st.st_size == 0) {
        ::close(fd_);
        throw std::runtime_error("empty file " + path);
    }
    if (st.st_size < 0 ||
        static_cast<std::uintmax_t>(st.st_size) > std::numeric_limits<size_t>::max()) {
        ::close(fd_);
        throw std::runtime_error("file size not representable " + path);
    }
    size_ = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (p == MAP_FAILED) {
        ::close(fd_);
        throw std::runtime_error("mmap failed for " + path);
    }
    madvise(p, size_, MADV_RANDOM);
    data_ = static_cast<const uint8_t*>(p);
#endif
}

MappedFile::~MappedFile() {
#if defined(_WIN32)
    if (data_) UnmapViewOfFile(data_);
    if (mapping_) CloseHandle(static_cast<HANDLE>(mapping_));
    if (file_) CloseHandle(static_cast<HANDLE>(file_));
#else
    if (data_) munmap(const_cast<uint8_t*>(data_), size_);
    if (fd_ >= 0) ::close(fd_);
#endif
}

// --------------------------------------------------------------------------
// GGUFValue
// --------------------------------------------------------------------------
uint64_t GGUFValue::as_u64() const {
    if (auto p = std::get_if<uint64_t>(&v)) return *p;
    if (auto p = std::get_if<int64_t>(&v)) return static_cast<uint64_t>(*p);
    if (auto p = std::get_if<bool>(&v)) return *p ? 1 : 0;
    throw std::runtime_error("GGUF value is not an integer");
}
int64_t GGUFValue::as_i64() const {
    if (auto p = std::get_if<int64_t>(&v)) return *p;
    if (auto p = std::get_if<uint64_t>(&v)) return static_cast<int64_t>(*p);
    throw std::runtime_error("GGUF value is not an integer");
}
double GGUFValue::as_f64() const {
    if (auto p = std::get_if<double>(&v)) return *p;
    if (auto p = std::get_if<uint64_t>(&v)) return static_cast<double>(*p);
    if (auto p = std::get_if<int64_t>(&v)) return static_cast<double>(*p);
    throw std::runtime_error("GGUF value is not numeric");
}
const std::string& GGUFValue::as_str() const {
    if (auto p = std::get_if<std::string>(&v)) return *p;
    throw std::runtime_error("GGUF value is not a string");
}
const std::vector<GGUFValue>& GGUFValue::as_array() const {
    if (auto p = std::get_if<std::vector<GGUFValue>>(&v)) return *p;
    throw std::runtime_error("GGUF value is not an array");
}
std::string quote_gguf_text(const std::string& value) {
    // Strings are arbitrary bytes, not necessarily valid UTF-8. Keep
    // diagnostics single-line and unambiguous without altering stored data.
    constexpr char hex[] = "0123456789ABCDEF";
    std::string result = "\"";
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') {
            result += '\\';
            result += static_cast<char>(ch);
        } else if (ch >= 0x20 && ch <= 0x7e) {
            result += static_cast<char>(ch);
        } else {
            result += "\\x";
            result += hex[ch >> 4];
            result += hex[ch & 15];
        }
    }
    result += '"';
    return result;
}
std::string GGUFValue::to_string(size_t max_items) const {
    // Diagnostic numbers must be independent of the process locale.
    // GGUF floats are retained as doubles, so keep enough significant
    // decimal digits to round-trip every finite stored value.
    std::ostringstream os;
    os.imbue(std::locale::classic());
    const auto render = [&](const auto& self, const GGUFValue& value) -> void {
        std::visit(
            [&](auto&& x) {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, std::string>) {
                    os << quote_gguf_text(x);
                } else if constexpr (std::is_same_v<T, std::vector<GGUFValue>>) {
                    os << '[';
                    const size_t shown = std::min(x.size(), max_items);
                    for (size_t i = 0; i < shown; ++i) {
                        if (i) os << ", ";
                        self(self, x[i]);
                    }
                    if (shown != x.size()) {
                        if (shown) os << ", ";
                        os << "... (" << x.size() << " items)";
                    }
                    os << ']';
                } else if constexpr (std::is_same_v<T, double>) {
                    if (std::isnan(x)) os << "nan";
                    else if (std::isinf(x)) os << (std::signbit(x) ? "-inf" : "inf");
                    else if (x == 0.0 && std::signbit(x)) os << "-0";
                    else os << std::setprecision(std::numeric_limits<double>::max_digits10) << x;
                } else if constexpr (std::is_same_v<T, bool>) {
                    os << (x ? "true" : "false");
                } else {
                    os << x;
                }
            },
            value.v);
    };
    render(render, *this);
    return os.str();
}

// --------------------------------------------------------------------------
// Parser
// --------------------------------------------------------------------------
namespace {
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    template <typename T>
    T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string read_string(uint64_t max_bytes = 1ull << 30,
                            const char* length_error = "GGUF string too long (corrupt file?)") {
        const uint64_t n = read<uint64_t>();
        if (n > max_bytes) throw std::runtime_error(length_error);
        need(static_cast<size_t>(n));
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(n));
        pos_ += static_cast<size_t>(n);
        return s;
    }
    size_t pos() const { return pos_; }
    size_t remaining() const { return size_ - pos_; }

private:
    void need(size_t n) const {
        if (n > size_ - pos_) throw std::runtime_error("GGUF header truncated");
    }
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

// GGUF v3 identifiers have smaller byte limits than string values.
// A metadata key consists of dot-separated lower_snake_case components;
// numeric components (e.g. general.base_model.0.name) are permitted.
constexpr uint64_t MAX_METADATA_KEY_BYTES = 65535;
constexpr uint64_t MAX_TENSOR_NAME_BYTES = 64;

bool valid_metadata_key(const std::string& key) {
    bool need_alnum = true;
    for (unsigned char ch : key) {
        const bool alnum = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9');
        if (alnum) {
            need_alnum = false;
        } else if ((ch == '.' || ch == '_') && !need_alnum) {
            need_alnum = true;
        } else {
            return false;
        }
    }
    return !need_alnum;
}

// RFC 3629 UTF-8 scalar sequences only. Validate identifiers without
// normalizing, replacing or changing any bytes. Metadata string values
// keep their existing byte-preserving behavior (e.g. token fragments).
bool valid_tensor_name_utf8(const std::string& name) {
    size_t i = 0;
    while (i < name.size()) {
        const auto lead = static_cast<uint8_t>(name[i++]);
        if (lead <= 0x7f) continue;
        size_t remaining;
        uint32_t cp;
        uint32_t minimum;
        if (lead >= 0xc2 && lead <= 0xdf) {
            remaining = 1;
            cp = lead & 0x1f;
            minimum = 0x80;
        } else if (lead >= 0xe0 && lead <= 0xef) {
            remaining = 2;
            cp = lead & 0x0f;
            minimum = 0x800;
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            remaining = 3;
            cp = lead & 0x07;
            minimum = 0x10000;
        } else {
            return false;
        }
        if (remaining > name.size() - i) return false;
        for (size_t j = 0; j < remaining; ++j) {
            const auto next = static_cast<uint8_t>(name[i++]);
            if ((next & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (next & 0x3f);
        }
        if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
            return false;
    }
    return true;
}

// Minimum serialized width, including prefixes for variable-length values.
size_t min_value_bytes(GGUFValueType t) {
    switch (t) {
        case GGUFValueType::UINT8:
        case GGUFValueType::INT8:
        case GGUFValueType::BOOL: return 1;
        case GGUFValueType::UINT16:
        case GGUFValueType::INT16: return 2;
        case GGUFValueType::UINT32:
        case GGUFValueType::INT32:
        case GGUFValueType::FLOAT32: return 4;
        case GGUFValueType::UINT64:
        case GGUFValueType::INT64:
        case GGUFValueType::FLOAT64:
        case GGUFValueType::STRING: return 8;
        case GGUFValueType::ARRAY: return 12;
    }
    throw std::runtime_error("unknown GGUF value type " + std::to_string(static_cast<uint32_t>(t)));
}

GGUFValue read_value(Cursor& c, GGUFValueType t, int depth = 0) {
    if (depth > 4) throw std::runtime_error("GGUF arrays nested too deeply");
    GGUFValue out;
    out.type = t;
    switch (t) {
        case GGUFValueType::UINT8: out.v = static_cast<uint64_t>(c.read<uint8_t>()); break;
        case GGUFValueType::INT8: out.v = static_cast<int64_t>(c.read<int8_t>()); break;
        case GGUFValueType::UINT16: out.v = static_cast<uint64_t>(c.read<uint16_t>()); break;
        case GGUFValueType::INT16: out.v = static_cast<int64_t>(c.read<int16_t>()); break;
        case GGUFValueType::UINT32: out.v = static_cast<uint64_t>(c.read<uint32_t>()); break;
        case GGUFValueType::INT32: out.v = static_cast<int64_t>(c.read<int32_t>()); break;
        case GGUFValueType::FLOAT32: out.v = static_cast<double>(c.read<float>()); break;
        case GGUFValueType::BOOL: {
            const auto v = c.read<uint8_t>();
            if (v > 1) throw std::runtime_error("invalid GGUF bool");
            out.v = v == 1;
            break;
        }
        case GGUFValueType::STRING: out.v = c.read_string(); break;
        case GGUFValueType::UINT64: out.v = c.read<uint64_t>(); break;
        case GGUFValueType::INT64: out.v = c.read<int64_t>(); break;
        case GGUFValueType::FLOAT64: out.v = c.read<double>(); break;
        case GGUFValueType::ARRAY: {
            const auto et = static_cast<GGUFValueType>(c.read<uint32_t>());
            const uint64_t n = c.read<uint64_t>();
            if (n > (1ull << 26)) throw std::runtime_error("GGUF array too large");
            // Validate even an empty array's element type, and bound the
            // allocation by the minimum bytes remaining in the mapping.
            if (n > c.remaining() / min_value_bytes(et))
                throw std::runtime_error("GGUF array exceeds remaining bytes");
            std::vector<GGUFValue> items;
            items.reserve(static_cast<size_t>(n));
            for (uint64_t i = 0; i < n; ++i) items.push_back(read_value(c, et, depth + 1));
            out.v = std::move(items);
            break;
        }
        default: throw std::runtime_error("unknown GGUF value type " + std::to_string(static_cast<uint32_t>(t)));
    }
    return out;
}
}  // namespace

GGUFFile::GGUFFile(const std::string& path) : file_(std::make_unique<MappedFile>(path)) {
    Cursor c(file_->data(), file_->size());
    const uint32_t magic = c.read<uint32_t>();
    if (std::memcmp(&magic, "GGUF", 4) != 0) throw std::runtime_error(path + ": not a GGUF file");
    version_ = c.read<uint32_t>();
    if (version_ != 3) throw std::runtime_error(path + ": unsupported GGUF version " + std::to_string(version_));
    const uint64_t n_tensors = c.read<uint64_t>();
    const uint64_t n_kv = c.read<uint64_t>();
    if (n_tensors > (1ull << 24) || n_kv > (1ull << 20)) throw std::runtime_error("GGUF counts implausible");

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.read_string(MAX_METADATA_KEY_BYTES, "GGUF metadata key too long");
        if (key.find('\0') != std::string::npos) throw std::runtime_error("NUL in metadata key");
        if (!valid_metadata_key(key)) throw std::runtime_error("invalid GGUF metadata key");
        if (metadata_.contains(key)) throw std::runtime_error("duplicate metadata key " + key);
        const auto t = static_cast<GGUFValueType>(c.read<uint32_t>());
        metadata_.emplace(std::move(key), read_value(c, t));
    }
    if (has("general.alignment")) {
        const auto& value = get("general.alignment");
        if (value.type != GGUFValueType::UINT32)
            throw std::runtime_error("GGUF alignment must be UINT32");
        const auto alignment = value.as_u64();
        if (alignment > std::numeric_limits<size_t>::max())
            throw std::runtime_error("GGUF alignment not representable");
        alignment_ = static_cast<size_t>(alignment);
    }
    if (alignment_ == 0 || (alignment_ & (alignment_ - 1))) throw std::runtime_error("GGUF alignment not a power of 2");

    struct Raw {
        std::string name;
        std::vector<int64_t> shape;
        GGMLType type;
        uint64_t offset;
        uint64_t end = 0;  // filled only after the payload extent is checked
    };
    std::vector<Raw> raws;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Raw r;
        r.name = c.read_string(MAX_TENSOR_NAME_BYTES, "GGUF tensor name too long");
        if (r.name.empty()) throw std::runtime_error("empty GGUF tensor name");
        if (r.name.find('\0') != std::string::npos) throw std::runtime_error("NUL in tensor name");
        if (!valid_tensor_name_utf8(r.name)) throw std::runtime_error("invalid UTF-8 in GGUF tensor name");
        const uint32_t n_dims = c.read<uint32_t>();
        if (n_dims == 0 || n_dims > 4) throw std::runtime_error(r.name + ": bad n_dims");
        std::vector<int64_t> ne(n_dims);
        int64_t elements = 1;
        for (auto& d : ne) {
            const auto dim = c.read<uint64_t>();
            if (dim == 0 || dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / elements))
                throw std::runtime_error(r.name + ": invalid tensor shape");
            d = static_cast<int64_t>(dim);
            elements *= d;
        }
        r.shape.assign(ne.rbegin(), ne.rend());  // ggml ne[0] is fastest -> numpy last
        r.type = static_cast<GGMLType>(c.read<uint32_t>());
        r.offset = c.read<uint64_t>();
        raws.push_back(std::move(r));
    }
    const size_t padding = (alignment_ - c.pos() % alignment_) % alignment_;
    if (padding > file_->size() - c.pos()) throw std::runtime_error("GGUF data offset past end of file");
    data_offset_ = c.pos() + padding;

    for (auto& r : raws) {
        if (tensors_.contains(r.name)) throw std::runtime_error("duplicate tensor name " + r.name);
        TensorView v;
        v.name = r.name;
        v.type = r.type;
        v.shape = r.shape;
        if (r.offset % alignment_) throw std::runtime_error(r.name + ": misaligned tensor offset");
        const auto data_size = file_->size() - data_offset_;
        if (r.offset > data_size) throw std::runtime_error(r.name + ": tensor offset past end of file");
        const size_t start = data_offset_ + static_cast<size_t>(r.offset);
        // Validate the contiguous row, not just the total element count.
        // Compare block counts against remaining bytes before multiplying.
        const int64_t block_elements = is_quantized(r.type) ? QK : 1;
        if (v.cols() % block_elements)
            throw std::runtime_error(r.name + ": tensor row not a multiple of block width");
        const auto block_bytes = type_nbytes(r.type, block_elements);
        const auto blocks = static_cast<uint64_t>(v.numel() / block_elements);
        if (blocks > (file_->size() - start) / block_bytes)
            throw std::runtime_error(r.name + ": tensor data past end of file");
        v.nbytes = static_cast<size_t>(blocks) * block_bytes;
        // The preceding checked remaining byte count also bounds this
        // relative endpoint by file_->size() - data_offset_.
        r.end = r.offset + v.nbytes;
        v.data = file_->data() + start;
        order_.push_back(r.name);
        tensors_.emplace(r.name, std::move(v));
    }

    // Distinct tensor records must describe disjoint payloads. Validate
    // the private descriptor inventory in offset order, without changing
    // the public header order or requiring contiguous storage. No padding
    // byte is treated as part of a tensor's payload.
    std::sort(raws.begin(), raws.end(), [](const Raw& a, const Raw& b) {
        return a.offset != b.offset ? a.offset < b.offset : a.name < b.name;
    });
    for (size_t i = 1; i < raws.size(); ++i) {
        const auto& previous = raws[i - 1];
        const auto& current = raws[i];
        if (current.offset < previous.end)
            throw std::runtime_error("overlapping tensor data: " + previous.name + " and " + current.name);
    }
}

const GGUFValue& GGUFFile::get(const std::string& key) const {
    auto it = metadata_.find(key);
    if (it == metadata_.end()) throw std::runtime_error("missing GGUF key " + key);
    return it->second;
}
uint64_t GGUFFile::get_u64(const std::string& key, uint64_t fallback) const {
    return has(key) ? get(key).as_u64() : fallback;
}
double GGUFFile::get_f64(const std::string& key, double fallback) const {
    return has(key) ? get(key).as_f64() : fallback;
}
std::string GGUFFile::get_str(const std::string& key, const std::string& fallback) const {
    return has(key) ? get(key).as_str() : fallback;
}
const TensorView& GGUFFile::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}
std::map<std::string, size_t> GGUFFile::bytes_by_type() const {
    std::map<std::string, size_t> out;
    for (auto& [_, t] : tensors_) out[type_name(t.type)] += t.nbytes;
    return out;
}

// --------------------------------------------------------------------------
// Synthetic writer
// --------------------------------------------------------------------------
namespace {
template <typename T>
void put(std::vector<uint8_t>& b, T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void pad_to(std::vector<uint8_t>& b, size_t align) {
    while (b.size() % align) b.push_back(0);
}
}  // namespace

void write_synthetic_gguf(const std::string& path, const std::map<std::string, std::string>& str_meta,
                          const std::map<std::string, uint32_t>& u32_meta,
                          const std::vector<SyntheticTensor>& tensors) {
    const size_t align = 32;
    std::vector<std::vector<uint8_t>> blobs;
    for (auto& t : tensors) {
        std::vector<uint8_t> blob(type_nbytes(t.type, static_cast<int64_t>(t.values.size())));
        switch (t.type) {
            case GGMLType::F32: std::memcpy(blob.data(), t.values.data(), blob.size()); break;
            case GGMLType::F16: {
                auto* h = reinterpret_cast<uint16_t*>(blob.data());
                for (size_t i = 0; i < t.values.size(); ++i) h[i] = fp32_to_fp16(t.values[i]);
                break;
            }
            case GGMLType::Q8_0:
                kernels::quantize_row_q8_0(t.values.data(), reinterpret_cast<BlockQ8_0*>(blob.data()),
                                           static_cast<int64_t>(t.values.size()));
                break;
            case GGMLType::Q4_0:
                kernels::quantize_row_q4_0(t.values.data(), reinterpret_cast<BlockQ4_0*>(blob.data()),
                                           static_cast<int64_t>(t.values.size()));
                break;
        }
        blobs.push_back(std::move(blob));
    }
    std::vector<uint8_t> h;
    h.insert(h.end(), {'G', 'G', 'U', 'F'});
    put<uint32_t>(h, 3);
    put<uint64_t>(h, tensors.size());
    put<uint64_t>(h, str_meta.size() + u32_meta.size() + 1);
    put_str(h, "general.alignment");
    put<uint32_t>(h, static_cast<uint32_t>(GGUFValueType::UINT32));
    put<uint32_t>(h, static_cast<uint32_t>(align));
    for (auto& [k, v] : str_meta) {
        put_str(h, k);
        put<uint32_t>(h, static_cast<uint32_t>(GGUFValueType::STRING));
        put_str(h, v);
    }
    for (auto& [k, v] : u32_meta) {
        put_str(h, k);
        put<uint32_t>(h, static_cast<uint32_t>(GGUFValueType::UINT32));
        put<uint32_t>(h, v);
    }
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        put_str(h, tensors[i].name);
        put<uint32_t>(h, static_cast<uint32_t>(tensors[i].shape.size()));
        for (auto it = tensors[i].shape.rbegin(); it != tensors[i].shape.rend(); ++it) put<uint64_t>(h, *it);
        put<uint32_t>(h, static_cast<uint32_t>(tensors[i].type));
        put<uint64_t>(h, off);
        off += blobs[i].size() + (align - blobs[i].size() % align) % align;
    }
    pad_to(h, align);
    for (auto& b : blobs) {
        h.insert(h.end(), b.begin(), b.end());
        pad_to(h, align);
    }
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size()));
}

}  // namespace prometheus
