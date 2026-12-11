cmake_minimum_required(VERSION 3.20)
project(prometheus_runtime VERSION 0.1.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# PROMETHEUS-60B C++20 inference runtime
#   prometheus_rt     static library (GGUF mmap loader, kernels, KV cache, MoE offload, engine)
#   prometheus-run    CLI (info / inspect / forward / generate / selftest / bench)
#   prometheus-tests  unit tests, registered with CTest
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(PROMETHEUS_NATIVE_SIMD "Compile AVX2/FMA (x86) kernels" ON)
option(PROMETHEUS_BUILD_TESTS "Build unit tests" ON)

add_library(prometheus_rt STATIC
  runtime_cpp/src/kernels_cpu.cpp
  runtime_cpp/src/gguf_loader.cpp
  runtime_cpp/src/kv_cache.cpp
  runtime_cpp/src/moe_offload.cpp
  runtime_cpp/src/engine.cpp
  # CUDA backend: driver API + NVRTC loaded at run time -> no nvcc / toolkit
  # needed to build; reports "unavailable" on hosts without an NVIDIA driver.
  runtime_cpp/src/cuda_backend.cpp
)
target_include_directories(prometheus_rt PUBLIC runtime_cpp/include)

find_package(Threads REQUIRED)
target_link_libraries(prometheus_rt PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(MSVC)
  target_compile_options(prometheus_rt PUBLIC /W4 /permissive- /utf-8 /EHsc /wd4244 /wd4267)
  target_compile_definitions(prometheus_rt PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX)
  if(PROMETHEUS_NATIVE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
    target_compile_options(prometheus_rt PUBLIC /arch:AVX2)
  endif()
else()
  target_compile_options(prometheus_rt PUBLIC -Wall -Wextra -Wno-sign-compare)
  if(PROMETHEUS_NATIVE_SIMD AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(prometheus_rt PUBLIC -mavx2 -mfma -mf16c)
  endif()
endif()

add_executable(prometheus-run runtime_cpp/src/main.cpp)
target_link_libraries(prometheus-run PRIVATE prometheus_rt)

if(PROMETHEUS_BUILD_TESTS)
  enable_testing()
  add_executable(prometheus-tests runtime_cpp/tests/test_runtime.cpp)
  target_link_libraries(prometheus-tests PRIVATE prometheus_rt)
  add_test(NAME runtime_unit_tests COMMAND prometheus-tests)
  add_test(NAME runtime_selftest COMMAND prometheus-run selftest)
  add_test(NAME runtime_info COMMAND prometheus-run info)
endif()
