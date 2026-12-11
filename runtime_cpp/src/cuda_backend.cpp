#include "cuda_backend.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#define PROM_CUDAAPI __stdcall
#else
#include <dlfcn.h>
#define PROM_CUDAAPI
#endif

namespace prometheus {
namespace {

// ---------------------------------------------------------------------------
// Minimal driver-API / NVRTC declarations (ABI-stable C interfaces)
// ---------------------------------------------------------------------------
using CUresult = int;
using CUdevice = int;
using CUdeviceptr = unsigned long long;
using CUcontext = struct CUctx_st*;
using CUmodule = struct CUmod_st*;
using CUfunction = struct CUfunc_st*;
using CUstream = struct CUstream_st*;
using nvrtcResult = int;
using nvrtcProgram = struct _nvrtcProgram*;

constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct DriverApi {
    CUresult(PROM_CUDAAPI* cuInit)(unsigned int);
    CUresult(PROM_CUDAAPI* cuDeviceGetCount)(int*);
    CUresult(PROM_CUDAAPI* cuDeviceGet)(CUdevice*, int);
    CUresult(PROM_CUDAAPI* cuDeviceGetName)(char*, int, CUdevice);
    CUresult(PROM_CUDAAPI* cuDeviceGetAttribute)(int*, int, CUdevice);
    CUresult(PROM_CUDAAPI* cuDeviceTotalMem)(size_t*, CUdevice);
    CUresult(PROM_CUDAAPI* cuDevicePrimaryCtxRetain)(CUcontext*, CUdevice);
    CUresult(PROM_CUDAAPI* cuCtxSetCurrent)(CUcontext);
    CUresult(PROM_CUDAAPI* cuCtxSynchronize)();
    CUresult(PROM_CUDAAPI* cuMemGetInfo)(size_t*, size_t*);
    CUresult(PROM_CUDAAPI* cuModuleLoadData)(CUmodule*, const void*);
    CUresult(PROM_CUDAAPI* cuModuleGetFunction)(CUfunction*, CUmodule, const char*);
    CUresult(PROM_CUDAAPI* cuMemAlloc)(CUdeviceptr*, size_t);
    CUresult(PROM_CUDAAPI* cuMemFree)(CUdeviceptr);
    CUresult(PROM_CUDAAPI* cuMemAllocHost)(void**, size_t);
    CUresult(PROM_CUDAAPI* cuMemFreeHost)(void*);
    CUresult(PROM_CUDAAPI* cuMemcpyHtoD)(CUdeviceptr, const void*, size_t);
    CUresult(PROM_CUDAAPI* cuMemcpyDtoH)(void*, CUdeviceptr, size_t);
    CUresult(PROM_CUDAAPI* cuLaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                           unsigned, CUstream, void**, void**);
    CUresult(PROM_CUDAAPI* cuGetErrorString)(CUresult, const char**);
};

struct NvrtcApi {
    nvrtcResult (*nvrtcCreateProgram)(nvrtcProgram*, const char*, const char*, int, const char* const*,
                                      const char* const*);
    nvrtcResult (*nvrtcCompileProgram)(nvrtcProgram, int, const char* const*);
    nvrtcResult (*nvrtcGetPTXSize)(nvrtcProgram, size_t*);
    nvrtcResult (*nvrtcGetPTX)(nvrtcProgram, char*);
    nvrtcResult (*nvrtcGetProgramLogSize)(nvrtcProgram, size_t*);
    nvrtcResult (*nvrtcGetProgramLog)(nvrtcProgram, char*);
    nvrtcResult (*nvrtcDestroyProgram)(nvrtcProgram*);
};

// ---------------------------------------------------------------------------
// Portable dynamic loading
// ---------------------------------------------------------------------------
void* open_library(const std::string& name, bool full_path) {
#if defined(_WIN32)
    return full_path ? static_cast<void*>(LoadLibraryExA(name.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH))
                     : static_cast<void*>(LoadLibraryA(name.c_str()));
#else
    (void)full_path;
    return dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL);
#endif
}

void* symbol(void* lib, const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

template <typename F>
bool bind(void* lib, F& fn, const char* name) {
    fn = reinterpret_cast<F>(symbol(lib, name));
    return fn != nullptr;
}

// ---------------------------------------------------------------------------
// Kernels (compiled by NVRTC at run time).  One warp per output row; blocks
// are read bytewise because GGUF's 18/34-byte blocks are not 4-byte aligned.
// ---------------------------------------------------------------------------
const char* kKernelSource = R"CUDA(
extern "C" {
__device__ __forceinline__ float h2f(unsigned short h) {
    float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__global__ void gemv_f32(const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                         int rows, int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const float* r = w + (size_t)row * cols;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += 32) acc += r[i] * x[i];
    acc = warp_sum(acc);
    if (threadIdx.x == 0) y[row] = acc;
}
__global__ void gemv_f16(const unsigned short* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                         int rows, int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const unsigned short* r = w + (size_t)row * cols;
    float acc = 0.f;
    for (int i = threadIdx.x; i < cols; i += 32) acc += h2f(r[i]) * x[i];
    acc = warp_sum(acc);
    if (threadIdx.x == 0) y[row] = acc;
}
// Quantised kernels: 4 lanes cooperate on one GGUF block, so a warp walks 8
// consecutive blocks (272 B for Q8_0, 144 B for Q4_0) per iteration and every
// load instruction stays inside a few contiguous cache sectors.  (The first
// version gave each lane a whole block, i.e. a 18/34-byte lane stride, which
// left the Q4_0 kernel at ~12% of DRAM bandwidth on an RTX 4060.)  x is
// 128-byte aligned per block (cuMemAlloc base + b*32 floats), so float4 loads
// are legal; weight bytes are not 4-byte aligned and are read bytewise.
__global__ void gemv_q8_0(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                          int rows, int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const int nb = cols / 32;
    const int sub = threadIdx.x & 3;  // which 8-value slice of the block
    const unsigned char* r = w + (size_t)row * nb * 34;
    float acc = 0.f;
    for (int b = threadIdx.x >> 2; b < nb; b += 8) {
        const unsigned char* blk = r + b * 34;
        const float d = h2f((unsigned short)(blk[0] | (blk[1] << 8)));
        const unsigned char* q = blk + 2 + sub * 8;
        const float4* xb = reinterpret_cast<const float4*>(x + b * 32 + sub * 8);
        const float4 x0 = xb[0], x1 = xb[1];
        const float s = (float)(signed char)q[0] * x0.x + (float)(signed char)q[1] * x0.y +
                        (float)(signed char)q[2] * x0.z + (float)(signed char)q[3] * x0.w +
                        (float)(signed char)q[4] * x1.x + (float)(signed char)q[5] * x1.y +
                        (float)(signed char)q[6] * x1.z + (float)(signed char)q[7] * x1.w;
        acc += d * s;
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) y[row] = acc;
}
__global__ void gemv_q4_0(const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
                          int rows, int cols) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    const int nb = cols / 32;
    const int sub = threadIdx.x & 3;  // bytes 4*sub..4*sub+3 -> weights j and j+16
    const unsigned char* r = w + (size_t)row * nb * 18;
    float acc = 0.f;
    for (int b = threadIdx.x >> 2; b < nb; b += 8) {
        const unsigned char* blk = r + b * 18;
        const float d = h2f((unsigned short)(blk[0] | (blk[1] << 8)));
        const unsigned char* q = blk + 2 + sub * 4;
        const float4 xl = *reinterpret_cast<const float4*>(x + b * 32 + sub * 4);
        const float4 xh = *reinterpret_cast<const float4*>(x + b * 32 + 16 + sub * 4);
        const float s = (float)((int)(q[0] & 15) - 8) * xl.x + (float)((int)(q[1] & 15) - 8) * xl.y +
                        (float)((int)(q[2] & 15) - 8) * xl.z + (float)((int)(q[3] & 15) - 8) * xl.w +
                        (float)((int)(q[0] >> 4) - 8) * xh.x + (float)((int)(q[1] >> 4) - 8) * xh.y +
                        (float)((int)(q[2] >> 4) - 8) * xh.z + (float)((int)(q[3] >> 4) - 8) * xh.w;
        acc += d * s;
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) y[row] = acc;
}
__global__ void silu_mul(float* __restrict__ g, const float* __restrict__ u, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float a = g[i]; g[i] = a / (1.f + expf(-a)) * u[i]; }
}
}
)CUDA";

constexpr unsigned kRowsPerBlock = 8;

// ---------------------------------------------------------------------------
// Runtime singleton
// ---------------------------------------------------------------------------
class CudaRuntime {
public:
    static CudaRuntime& get() {
        static CudaRuntime rt;
        return rt;
    }

    CudaInfo info;
    DriverApi cu{};

    void check(CUresult r, const char* what) const {
        if (r == 0) return;
        const char* msg = nullptr;
        if (cu.cuGetErrorString) cu.cuGetErrorString(r, &msg);
        throw std::runtime_error(std::string("CUDA ") + what + " failed: " + (msg ? msg : std::to_string(r)));
    }
    void require() const {
        if (!info.available) throw std::runtime_error("CUDA unavailable: " + info.reason);
    }
    CUdeviceptr alloc(size_t n) {
        require();
        CUdeviceptr p = 0;
        check(cu.cuMemAlloc(&p, n ? n : 1), "cuMemAlloc");
        return p;
    }
    void free(CUdeviceptr p) {
        if (p) cu.cuMemFree(p);
    }
    void h2d(CUdeviceptr d, const void* h, size_t n) { check(cu.cuMemcpyHtoD(d, h, n), "cuMemcpyHtoD"); }
    void d2h(void* h, CUdeviceptr d, size_t n) { check(cu.cuMemcpyDtoH(h, d, n), "cuMemcpyDtoH"); }
    void sync() { check(cu.cuCtxSynchronize(), "cuCtxSynchronize"); }

    void gemv(GGMLType t, CUdeviceptr w, CUdeviceptr x, CUdeviceptr y, int rows, int cols) {
        CUfunction f = t == GGMLType::F32 ? k_f32_ : t == GGMLType::F16 ? k_f16_ : t == GGMLType::Q8_0 ? k_q8_ : k_q4_;
        void* args[] = {&w, &x, &y, &rows, &cols};
        const unsigned grid = (static_cast<unsigned>(rows) + kRowsPerBlock - 1) / kRowsPerBlock;
        check(cu.cuLaunchKernel(f, grid, 1, 1, 32, kRowsPerBlock, 1, 0, nullptr, args, nullptr), "launch gemv");
    }
    void silu_mul(CUdeviceptr g, CUdeviceptr u, int n) {
        void* args[] = {&g, &u, &n};
        check(cu.cuLaunchKernel(k_silu_, (static_cast<unsigned>(n) + 255) / 256, 1, 1, 256, 1, 1, 0, nullptr, args,
                                nullptr),
              "launch silu_mul");
    }

    // Reusable scratch buffers for the SwiGLU path.
    CUdeviceptr scratch(int slot, size_t bytes) {
        auto& s = scratch_[static_cast<size_t>(slot)];
        if (s.second < bytes) {
            free(s.first);
            s.first = alloc(bytes);
            s.second = bytes;
        }
        return s.first;
    }

private:
    CudaRuntime() {
        try {
            init();
        } catch (const std::exception& ex) {
            info.available = false;
            info.reason = ex.what();
        }
    }

    void init() {
#if defined(_WIN32)
        const char* driver_name = "nvcuda.dll";
#else
        const char* driver_name = "libcuda.so.1";
#endif
        void* drv = open_library(driver_name, false);
        if (!drv) throw std::runtime_error(std::string("driver library not found (") + driver_name + ")");
        bool ok = bind(drv, cu.cuInit, "cuInit") && bind(drv, cu.cuDeviceGetCount, "cuDeviceGetCount") &&
                  bind(drv, cu.cuDeviceGet, "cuDeviceGet") && bind(drv, cu.cuDeviceGetName, "cuDeviceGetName") &&
                  bind(drv, cu.cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
                  bind(drv, cu.cuDeviceTotalMem, "cuDeviceTotalMem_v2") &&
                  bind(drv, cu.cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
                  bind(drv, cu.cuCtxSetCurrent, "cuCtxSetCurrent") &&
                  bind(drv, cu.cuCtxSynchronize, "cuCtxSynchronize") && bind(drv, cu.cuMemGetInfo, "cuMemGetInfo_v2") &&
                  bind(drv, cu.cuModuleLoadData, "cuModuleLoadData") &&
                  bind(drv, cu.cuModuleGetFunction, "cuModuleGetFunction") && bind(drv, cu.cuMemAlloc, "cuMemAlloc_v2") &&
                  bind(drv, cu.cuMemFree, "cuMemFree_v2") && bind(drv, cu.cuMemAllocHost, "cuMemAllocHost_v2") &&
                  bind(drv, cu.cuMemFreeHost, "cuMemFreeHost") && bind(drv, cu.cuMemcpyHtoD, "cuMemcpyHtoD_v2") &&
                  bind(drv, cu.cuMemcpyDtoH, "cuMemcpyDtoH_v2") && bind(drv, cu.cuLaunchKernel, "cuLaunchKernel") &&
                  bind(drv, cu.cuGetErrorString, "cuGetErrorString");
        if (!ok) throw std::runtime_error("driver library is missing required entry points");
        check(cu.cuInit(0), "cuInit");
        int count = 0;
        check(cu.cuDeviceGetCount(&count), "cuDeviceGetCount");
        if (count == 0) throw std::runtime_error("no CUDA devices");
        CUdevice dev = 0;
        check(cu.cuDeviceGet(&dev, 0), "cuDeviceGet");
        char name[256] = {0};
        cu.cuDeviceGetName(name, sizeof(name) - 1, dev);
        info.device = name;
        cu.cuDeviceGetAttribute(&info.cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cu.cuDeviceGetAttribute(&info.cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        cu.cuDeviceTotalMem(&info.total_mem, dev);
        CUcontext ctx = nullptr;
        check(cu.cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
        check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
        size_t total = 0;
        cu.cuMemGetInfo(&info.free_mem, &total);

        compile_kernels();
        info.available = true;
    }

    void compile_kernels() {
        NvrtcApi nv{};
        void* lib = nullptr;
        if (const char* env = std::getenv("PROMETHEUS_NVRTC")) {
#if defined(_WIN32)
            // NVRTC lazily LoadLibrary()s nvrtc-builtins64_*.dll by bare name at
            // compile time, so its directory must be on the DLL search path.
            std::string dir(env);
            const size_t slash = dir.find_last_of("\\/");
            if (slash != std::string::npos) SetDllDirectoryA(dir.substr(0, slash).c_str());
#endif
            lib = open_library(env, true);
            if (lib) info.nvrtc = env;
        }
#if defined(_WIN32)
        const char* names[] = {"nvrtc64_130_0.dll", "nvrtc64_120_0.dll", "nvrtc64_112_0.dll"};
#else
        const char* names[] = {"libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"};
#endif
        for (const char* n : names) {
            if (lib) break;
            lib = open_library(n, false);
            if (lib) info.nvrtc = n;
        }
        if (!lib) throw std::runtime_error("NVRTC not found (set PROMETHEUS_NVRTC to nvrtc64_*.dll / libnvrtc.so)");
        const bool ok = bind(lib, nv.nvrtcCreateProgram, "nvrtcCreateProgram") &&
                        bind(lib, nv.nvrtcCompileProgram, "nvrtcCompileProgram") &&
                        bind(lib, nv.nvrtcGetPTXSize, "nvrtcGetPTXSize") && bind(lib, nv.nvrtcGetPTX, "nvrtcGetPTX") &&
                        bind(lib, nv.nvrtcGetProgramLogSize, "nvrtcGetProgramLogSize") &&
                        bind(lib, nv.nvrtcGetProgramLog, "nvrtcGetProgramLog") &&
                        bind(lib, nv.nvrtcDestroyProgram, "nvrtcDestroyProgram");
        if (!ok) throw std::runtime_error("NVRTC library is missing required entry points");

        nvrtcProgram prog = nullptr;
        if (nv.nvrtcCreateProgram(&prog, kKernelSource, "prometheus_kernels.cu", 0, nullptr, nullptr) != 0)
            throw std::runtime_error("nvrtcCreateProgram failed");
        const std::string arch = "--gpu-architecture=compute_" + std::to_string(info.cc_major) + std::to_string(info.cc_minor);
        const char* opts[] = {arch.c_str(), "--use_fast_math", "--std=c++17"};
        const nvrtcResult rc = nv.nvrtcCompileProgram(prog, 3, opts);
        if (rc != 0) {
            size_t n = 0;
            nv.nvrtcGetProgramLogSize(prog, &n);
            std::string log(n, '\0');
            nv.nvrtcGetProgramLog(prog, log.data());
            nv.nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC compile failed: " + log);
        }
        size_t ptx_size = 0;
        nv.nvrtcGetPTXSize(prog, &ptx_size);
        std::string ptx(ptx_size, '\0');
        nv.nvrtcGetPTX(prog, ptx.data());
        nv.nvrtcDestroyProgram(&prog);

        CUmodule mod = nullptr;
        check(cu.cuModuleLoadData(&mod, ptx.c_str()), "cuModuleLoadData");
        check(cu.cuModuleGetFunction(&k_f32_, mod, "gemv_f32"), "get gemv_f32");
        check(cu.cuModuleGetFunction(&k_f16_, mod, "gemv_f16"), "get gemv_f16");
        check(cu.cuModuleGetFunction(&k_q8_, mod, "gemv_q8_0"), "get gemv_q8_0");
        check(cu.cuModuleGetFunction(&k_q4_, mod, "gemv_q4_0"), "get gemv_q4_0");
        check(cu.cuModuleGetFunction(&k_silu_, mod, "silu_mul"), "get silu_mul");
    }

    CUfunction k_f32_ = nullptr, k_f16_ = nullptr, k_q8_ = nullptr, k_q4_ = nullptr, k_silu_ = nullptr;
    std::pair<CUdeviceptr, size_t> scratch_[4] = {};
};

std::mutex g_cuda_mutex;

class CudaBackend final : public MemoryBackend {
public:
    std::string name() const override { return "cuda:" + CudaRuntime::get().info.device; }
    uint8_t* allocate(size_t bytes) override {
        return reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(CudaRuntime::get().alloc(bytes)));
    }
    void release(uint8_t* p, size_t) override { CudaRuntime::get().free(reinterpret_cast<uintptr_t>(p)); }
    void upload(uint8_t* dst, const uint8_t* src, size_t bytes) override {
        CudaRuntime::get().h2d(reinterpret_cast<uintptr_t>(dst), src, bytes);
    }
    bool host_accessible() const override { return false; }
};

CUdeviceptr dptr(const void* p) { return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p)); }

}  // namespace

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------
const CudaInfo& cuda_info() {
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    return CudaRuntime::get().info;
}

std::unique_ptr<MemoryBackend> make_cuda_backend() {
    if (!cuda_info().available) return nullptr;
    return std::make_unique<CudaBackend>();
}

void cuda_matvec(const TensorView& w, const float* x, float* y) {
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    auto& rt = CudaRuntime::get();
    rt.require();
    const int rows = static_cast<int>(w.rows()), cols = static_cast<int>(w.cols());
    CUdeviceptr dw = rt.alloc(w.nbytes);
    CUdeviceptr dx = rt.scratch(0, static_cast<size_t>(cols) * 4);
    CUdeviceptr dy = rt.scratch(1, static_cast<size_t>(rows) * 4);
    rt.h2d(dw, w.data, w.nbytes);
    rt.h2d(dx, x, static_cast<size_t>(cols) * 4);
    rt.gemv(w.type, dw, dx, dy, rows, cols);
    rt.d2h(y, dy, static_cast<size_t>(rows) * 4);
    rt.free(dw);
}

void cuda_swiglu(const ExpertSlices& dev, const float* x, float* y) {
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    auto& rt = CudaRuntime::get();
    rt.require();
    const int H = static_cast<int>(dev.gate.cols()), m = static_cast<int>(dev.gate.rows());
    CUdeviceptr dx = rt.scratch(0, static_cast<size_t>(H) * 4);
    CUdeviceptr dg = rt.scratch(1, static_cast<size_t>(m) * 4);
    CUdeviceptr du = rt.scratch(2, static_cast<size_t>(m) * 4);
    CUdeviceptr dy = rt.scratch(3, static_cast<size_t>(H) * 4);
    rt.h2d(dx, x, static_cast<size_t>(H) * 4);
    rt.gemv(dev.gate.type, dptr(dev.gate.data), dx, dg, m, H);
    rt.gemv(dev.up.type, dptr(dev.up.data), dx, du, m, H);
    rt.silu_mul(dg, du, m);
    rt.gemv(dev.down.type, dptr(dev.down.data), dg, dy, H, m);
    rt.d2h(y, dy, static_cast<size_t>(H) * 4);  // synchronous copy also orders the kernels
}

CudaBench cuda_bench(size_t megabytes) {
    std::lock_guard<std::mutex> lock(g_cuda_mutex);
    auto& rt = CudaRuntime::get();
    rt.require();
    CudaBench b;
    const size_t bytes = megabytes << 20;
    CUdeviceptr d = rt.alloc(bytes);
    using clk = std::chrono::steady_clock;
    auto secs = [](clk::time_point t0) { return std::chrono::duration<double>(clk::now() - t0).count(); };

    void* pinned = nullptr;
    rt.check(rt.cu.cuMemAllocHost(&pinned, bytes), "cuMemAllocHost");
    std::memset(pinned, 1, bytes);
    rt.h2d(d, pinned, bytes);  // warm-up
    auto t0 = clk::now();
    for (int i = 0; i < 5; ++i) rt.h2d(d, pinned, bytes);
    b.h2d_pinned_gbs = 5.0 * static_cast<double>(bytes) / secs(t0) / 1e9;
    rt.cu.cuMemFreeHost(pinned);

    std::vector<uint8_t> pageable(bytes, 1);
    rt.h2d(d, pageable.data(), bytes);
    t0 = clk::now();
    for (int i = 0; i < 5; ++i) rt.h2d(d, pageable.data(), bytes);
    b.h2d_pageable_gbs = 5.0 * static_cast<double>(bytes) / secs(t0) / 1e9;

    // Q4_0 GEMV over the whole buffer: rows x 4096 columns.
    const int cols = 4096;
    const int rows = static_cast<int>(bytes / type_nbytes(GGMLType::Q4_0, cols));
    for (size_t i = 0; i < pageable.size(); i += 18) {  // small finite fp16 scales
        pageable[i] = 0x00;
        if (i + 1 < pageable.size()) pageable[i + 1] = 0x1c;
    }
    rt.h2d(d, pageable.data(), static_cast<size_t>(rows) * type_nbytes(GGMLType::Q4_0, cols));
    std::vector<float> x(static_cast<size_t>(cols), 0.5f);
    CUdeviceptr dx = rt.scratch(0, static_cast<size_t>(cols) * 4);
    CUdeviceptr dy = rt.scratch(1, static_cast<size_t>(rows) * 4);
    rt.h2d(dx, x.data(), x.size() * 4);
    rt.gemv(GGMLType::Q4_0, d, dx, dy, rows, cols);
    rt.sync();
    t0 = clk::now();
    const int iters = 20;
    for (int i = 0; i < iters; ++i) rt.gemv(GGMLType::Q4_0, d, dx, dy, rows, cols);
    rt.sync();
    const double s = secs(t0);
    b.gemv_q4_0_ms = s * 1000.0 / iters;
    b.gemv_q4_0_gbs = static_cast<double>(rows) * type_nbytes(GGMLType::Q4_0, cols) * iters / s / 1e9;
    rt.free(d);
    return b;
}

}  // namespace prometheus
