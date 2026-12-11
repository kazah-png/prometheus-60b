// CUDA expert backend without a build-time CUDA dependency.
//
// The CUDA *driver* API (nvcuda.dll / libcuda.so.1, shipped with every NVIDIA
// driver) and NVRTC (nvrtc64_*.dll / libnvrtc.so) are loaded at run time.  The
// GEMV / SwiGLU kernels are CUDA C source strings compiled by NVRTC for the
// detected compute capability on first use.  Consequences:
//   * the runtime always builds with a plain C++ compiler (no nvcc),
//   * the same binary runs on CPU-only hosts (cuda_info().available == false),
//   * on a GPU host the routed-expert LRU cache lives in real device memory and
//     expert FFNs execute on the GPU, while attention stays on the CPU.
//
// NVRTC lookup order: $PROMETHEUS_NVRTC (full path), then nvrtc64_{130,120,112}_0.dll
// (Windows) / libnvrtc.so.{13,12} (Linux) on the loader search path.
#pragma once

#include <cstddef>
#include <string>

#include "moe_offload.hpp"
#include "tensor.hpp"

namespace prometheus {

struct CudaInfo {
    bool available = false;
    std::string reason;  // why not available
    std::string device;
    int cc_major = 0;
    int cc_minor = 0;
    size_t total_mem = 0;
    size_t free_mem = 0;
    std::string nvrtc;
};

// Lazily initialises the driver, context and kernels (thread-safe, once).
const CudaInfo& cuda_info();

// Upload W, run the GPU GEMV, download y.  For testing against the CPU kernels.
void cuda_matvec(const TensorView& w, const float* x, float* y);

// SwiGLU expert with weights already resident in device memory (views whose
// `data` are device pointers, as returned by an ExpertCache with the CUDA backend).
void cuda_swiglu(const ExpertSlices& device_views, const float* x, float* y);

struct CudaBench {
    double h2d_pinned_gbs = 0;
    double h2d_pageable_gbs = 0;
    double gemv_q4_0_gbs = 0;
    double gemv_q4_0_ms = 0;
};
// Measures transfer and kernel bandwidth on the executing machine.
CudaBench cuda_bench(size_t megabytes);

}  // namespace prometheus
