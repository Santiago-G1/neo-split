cmake_minimum_required(VERSION 3.24)
project(solo_p100 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60)
endif()
# -ftz=false: the lane-sliced kernels (ls.cuh) read quant fields as denormal floats; never --use_fast_math
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -ftz=false")
# NEO_PORTABLE: one library that runs on other machines (the release file and ./neo setup --build): the CUDA runtime,
# libstdc++ and libgcc linked in, and no line info (it would carry this machine's paths)
option(NEO_PORTABLE "self-contained engine library" OFF)
if(NEO_PORTABLE)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}/=")
else()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")

find_package(CUDAToolkit REQUIRED)

# llama.cpp tree, for the reference tests and tools only (the engine does not link it)
set(LLAMA_DIR "" CACHE PATH "llama.cpp source+build tree (optional; built with -DBUILD_SHARED_LIBS=ON)")

set(SOLO_SRC
  src/gguf.cpp
  src/mem.cpp
  src/scratch.cpp
  src/matvec.cu
  src/ops.cu
  src/gemm.cu
  src/gemmn_a.cu
  src/gemmn_b.cu
  src/gemmn_c.cu
  src/gemmn_d.cu
  src/gemms.cu
  src/idx.cu
  src/kvs.cu
  src/pages.cpp
  src/disk.cpp
  src/sample.cu
  src/gen.cpp
  src/model.cu
  src/vision.cu
  src/vmm.cpp
)
add_library(solo STATIC ${SOLO_SRC})
target_include_directories(solo PUBLIC src)
if(NEO_PORTABLE)
  target_link_libraries(solo PUBLIC CUDA::cudart_static)
  target_link_options(solo PUBLIC -static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
else()
  find_library(CUDA_DRIVER cuda REQUIRED)
  target_link_libraries(solo PUBLIC CUDA::cudart ${CUDA_DRIVER})
endif()
set_target_properties(solo PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)

add_executable(solo_cli tools/solo_cli.cpp)
target_link_libraries(solo_cli PRIVATE solo)
add_executable(solo_split tools/solo_split.cpp)
target_link_libraries(solo_split PRIVATE solo)

# reference tests against ggml
if(LLAMA_DIR AND EXISTS "${LLAMA_DIR}/build/bin/libggml-base.so")
  add_executable(test_quant tests/test_quant.cu)
  target_include_directories(test_quant PRIVATE ${LLAMA_DIR}/ggml/include)
  target_link_directories(test_quant PRIVATE ${LLAMA_DIR}/build/bin)
  target_link_libraries(test_quant PRIVATE solo ggml-base ggml-cpu)
  set_target_properties(test_quant PROPERTIES BUILD_RPATH "${LLAMA_DIR}/build/bin")

  add_executable(ref_llama tools/ref_llama.cpp)
  target_include_directories(ref_llama PRIVATE ${LLAMA_DIR}/include ${LLAMA_DIR}/ggml/include)
  target_link_directories(ref_llama PRIVATE ${LLAMA_DIR}/build/bin)
  target_link_libraries(ref_llama PRIVATE llama ggml ggml-base)
  set_target_properties(ref_llama PROPERTIES BUILD_RPATH "${LLAMA_DIR}/build/bin;${CUDAToolkit_LIBRARY_DIR}")
endif()

add_executable(test_vision tools/test_vision.cpp)
target_link_libraries(test_vision PRIVATE solo)

add_executable(bench_mv tests/bench_mv.cu)
target_link_libraries(bench_mv PRIVATE solo)
add_executable(bench_xe tests/bench_xe.cu)
target_link_libraries(bench_xe PRIVATE solo)
add_executable(bench_moe tests/bench_moe.cu)
target_link_libraries(bench_moe PRIVATE solo)

add_library(solo_api SHARED src/api.cpp src/split_api.cpp)
target_link_libraries(solo_api PRIVATE solo)
add_executable(bench_ls tests/bench_ls.cu)
target_link_libraries(bench_ls PRIVATE solo)
add_executable(test_ls tests/test_ls.cu)
target_link_libraries(test_ls PRIVATE solo)
add_executable(bench_hc tests/bench_hc.cu)
target_link_libraries(bench_hc PRIVATE solo)

# sampler check against the exact softmax (bench/samp_check.py)
add_executable(test_sample tests/test_sample.cu)
target_link_libraries(test_sample PRIVATE solo)
add_executable(bench_gh tests/bench_gh.cu)
target_link_libraries(bench_gh PRIVATE solo)
add_executable(bench_tail tests/bench_tail.cu)
target_link_libraries(bench_tail PRIVATE solo)

# Phase 0 of the multi-card plan (docs/UNITY-PLAN.md): one pinned page, two cards, one process
add_executable(test_shared_store tests/test_shared_store.cu)
target_link_libraries(test_shared_store PRIVATE solo)

# Phase 2: a conversation parked on one card, handed to another, continued bit-identically. Loads the C API, so it tests
# exactly what the server calls.
add_executable(test_multi_ctx tests/test_multi_ctx.cu)
target_link_libraries(test_multi_ctx PRIVATE ${CMAKE_DL_LIBS})

# The same prompt and seed through two engine libraries: the regression check for the per-model scratch (plan section 9.3)
add_executable(cmp_lib tests/cmp_lib.cu)
target_link_libraries(cmp_lib PRIVATE ${CMAKE_DL_LIBS})

# The store sizes computed from the model file must be exactly what the loaded model uses (the pool makes the store first)
add_executable(test_store_sizes tests/test_store_sizes.cu)
target_link_libraries(test_store_sizes PRIVATE ${CMAKE_DL_LIBS})
