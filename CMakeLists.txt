cmake_minimum_required(VERSION 3.18)
project(waverattle VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(WAVERATTLE_SIMD "AUTO" CACHE STRING "SIMD instruction set: AUTO, AVX512, AVX2, PORTABLE")
set_property(CACHE WAVERATTLE_SIMD PROPERTY STRINGS "AUTO" "AVX512" "AVX2" "PORTABLE")
option(WAVERATTLE_MARCH_NATIVE "Enable -march=native for local hardware tuning" OFF)
option(WAVERATTLE_ENABLE_OPENMP "Enable OpenMP multithreading when available" ON)

add_executable(waverattle
    native/standalone_main.cpp
    native/bem_hmatrix.cpp
    native/bvh8_avx512.cpp
    native/cuda_bridge.cpp
    native/fdtd_avx512.cpp
    native/fem_bem.cpp
    native/gemm_surrogate_avx512.cpp
    native/ipc_server.cpp
    native/mesh_geom.cpp
    native/multiphysics.cpp
)

target_include_directories(waverattle PRIVATE native)

if(MSVC)
    target_compile_options(waverattle PRIVATE /O2)
else()
    target_compile_options(waverattle PRIVATE -O3)
    if(WAVERATTLE_MARCH_NATIVE)
        target_compile_options(waverattle PRIVATE -march=native)
    endif()
    if(WAVERATTLE_SIMD STREQUAL "AVX512")
        target_compile_options(waverattle PRIVATE -mavx512f -mavx512dq -mavx512vl -mavx512bw -mfma)
    elseif(WAVERATTLE_SIMD STREQUAL "AVX2")
        target_compile_options(waverattle PRIVATE -mavx2 -mfma)
    elseif(WAVERATTLE_SIMD STREQUAL "AUTO")
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(waverattle PRIVATE -mavx2 -mfma)
        endif()
    endif()
endif()

if(WAVERATTLE_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(waverattle PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

if(UNIX AND NOT APPLE)
    target_link_libraries(waverattle PRIVATE dl m rt)
elseif(APPLE)
    target_link_libraries(waverattle PRIVATE dl m)
endif()
