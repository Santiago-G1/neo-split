cmake_minimum_required(VERSION 3.24)
project(ProjectMuse LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 60)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --expt-relaxed-constexpr -ftz=false")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_executable(muse_probe
    src/main.cpp
    src/gguf.cpp
    src/prefill_gemm.cu
    src/gemm_f32.cu
    src/ops.cu
    src/attn.cu
    src/ops_test.cpp
    src/attn_test.cpp
    src/engine.cpp
    src/draft.cu
    src/serve.cpp
)

target_include_directories(muse_probe PRIVATE src ${CUDAToolkit_INCLUDE_DIRS})
target_compile_options(muse_probe PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=ivybridge -ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
target_link_libraries(muse_probe PRIVATE CUDA::cudart CUDA::cublas Threads::Threads)
