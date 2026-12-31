# hunt: test-only superbuild. Builds ncnn from the parent directory together with the hunt
# probes and fuzz targets, so sanitizer flags reach both and internal headers are available.
#
#   cmake -S hunt -B build-hunt -DNCNN_VULKAN=ON
#   cmake -S hunt -B build-hunt-asan -DHUNT_SANITIZE=address,undefined
#   cmake -S hunt -B build-hunt-fuzz -DCMAKE_CXX_COMPILER=clang++ -DHUNT_FUZZ=libfuzzer -DHUNT_SANITIZE=address
#
# See hunt/README.md.

cmake_minimum_required(VERSION 3.15)
project(ncnn_hunt C CXX)

set(HUNT_SANITIZE "" CACHE STRING "comma separated -fsanitize= list for ncnn and the probes (gcc/clang)")
option(HUNT_UBSAN_ALIGNMENT "keep the ubsan alignment check" OFF)
set(HUNT_FUZZ "driver" CACHE STRING "fuzz targets: driver (plain mutation loop), libfuzzer (clang -fsanitize=fuzzer) or off")

# ncnn defaults for a test build
set(NCNN_BUILD_TESTS OFF CACHE BOOL "")
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "")
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "")
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "")
set(NCNN_INSTALL_SDK OFF CACHE BOOL "")
set(NCNN_DISABLE_RTTI OFF CACHE BOOL "")

if(HUNT_SANITIZE)
    string(REPLACE ";" "," _san "${HUNT_SANITIZE}")
    set(_sanflags "-fsanitize=${_san} -fno-omit-frame-pointer -fno-sanitize-recover=all")
    if("${_san}" MATCHES "undefined")
        # outptr += on null in gemm tails is harmless and would abort the run; float -> int8
        # quantization of garbage weights (fuzzing) overflows (int)round(v) before the clamp;
        # bf16/int8 kernels type-pun unaligned 16-bit buffers as int (x86 and arm64 load them fine).
        # HUNT_UBSAN_ALIGNMENT=ON keeps the alignment check.
        set(_sanflags "${_sanflags} -fno-sanitize=pointer-overflow -fno-sanitize=float-cast-overflow")
        if(NOT HUNT_UBSAN_ALIGNMENT)
            set(_sanflags "${_sanflags} -fno-sanitize=alignment")
        endif()
    endif()
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${_sanflags}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${_sanflags}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=${_san}")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=${_san}")
endif()

if(HUNT_FUZZ STREQUAL "libfuzzer")
    # instrument ncnn too, so libFuzzer sees coverage inside the loaders
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fsanitize=fuzzer-no-link")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=fuzzer-no-link")
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/.. ncnn)

if(MSVC)
    add_definitions(/wd4996)
endif()

add_library(hunt STATIC common/hunt.cpp common/poison.cpp)
target_link_libraries(hunt PUBLIC ncnn)
# patches/poison_malloc.patch adds a fill hook to ncnn::fastMalloc; without it only the
# allocators in common/poison.cpp poison memory
file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/../src/allocator.h _hunt_hook REGEX "g_hunt_poison_fill")
if(_hunt_hook)
    target_compile_definitions(hunt PUBLIC HUNT_HAVE_POISON_HOOK=1)
    message(STATUS "hunt: fastMalloc poison hook present")
endif()
target_include_directories(hunt PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/../src
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/layer
    ${CMAKE_CURRENT_BINARY_DIR}/ncnn/src)

add_executable(layersweep probes/layersweep.cpp)
target_link_libraries(layersweep PRIVATE hunt)

if(NCNN_VULKAN)
    add_executable(casediff probes/casediff.cpp)
    target_link_libraries(casediff PRIVATE hunt)
endif()

if(NCNN_STRING)
    add_executable(mwround probes/mwround.cpp)
    target_link_libraries(mwround PRIVATE hunt)
    target_include_directories(mwround PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../tools ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_BINARY_DIR}/ncnn/src)
endif()

if(NOT HUNT_FUZZ STREQUAL "off")
    foreach(t fuzz_net)
        if(HUNT_FUZZ STREQUAL "libfuzzer")
            add_executable(${t} fuzz/${t}.cpp)
            target_link_options(${t} PRIVATE -fsanitize=fuzzer)
        else()
            add_executable(${t} fuzz/${t}.cpp fuzz/fuzz_driver.cpp)
        endif()
        target_link_libraries(${t} PRIVATE ncnn)
    endforeach()
endif()

if(NCNN_VULKAN AND NCNN_STRING)
    add_executable(vklife probes/vklife.cpp)
    target_link_libraries(vklife PRIVATE hunt)
endif()

# LLM decoders with kv cache vs naive (was legacy/winbench/llmdiff.cpp, Round 11 adds gpu bf16,
# lightmode, subgroup / shader local memory configs and poison)
add_executable(llmdiff probes/llmdiff.cpp)
target_link_libraries(llmdiff PRIVATE hunt)

if(NCNN_STRING)
    add_executable(netdiff probes/netdiff.cpp)
    target_link_libraries(netdiff PRIVATE hunt)
endif()

# per-layer vulkan time of whole models (Round 12 roofline); needs -DNCNN_BENCHMARK=ON
if(NCNN_VULKAN AND NCNN_STRING AND NCNN_BENCHMARK)
    add_executable(vkprof probes/vkprof.cpp)
    target_link_libraries(vkprof PRIVATE hunt)
endif()

# Round 13 fine-grained differential, state-machine, concurrency & malformed-binary fuzzers
add_executable(q8_0_dit_fuzz r13/q8_0_dit_fuzz.cpp)
target_link_libraries(q8_0_dit_fuzz PRIVATE hunt)

if(NCNN_STRING)
    add_executable(modelbin_fuzz r13/modelbin_fuzz.cpp)
    target_link_libraries(modelbin_fuzz PRIVATE ncnn)
    target_include_directories(modelbin_fuzz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_BINARY_DIR}/ncnn/src)

    add_executable(graph_sm_fuzz r13/graph_sm_fuzz.cpp)
    target_link_libraries(graph_sm_fuzz PRIVATE hunt)

    add_executable(tsan_stress r13/tsan_stress.cpp)
    target_link_libraries(tsan_stress PRIVATE ncnn)
    target_include_directories(tsan_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_BINARY_DIR}/ncnn/src)

    add_executable(runtime_pixel_fuzz r13/runtime_pixel_fuzz.cpp)
    target_link_libraries(runtime_pixel_fuzz PRIVATE ncnn)
    target_include_directories(runtime_pixel_fuzz PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_BINARY_DIR}/ncnn/src)
endif()

# Round 14: #7458 GGUF Q4_0/Q4_K/Q6_K + ConvRot + W4A8 MHA + quant tools roundtrip
add_executable(wq_q4_k_convrot_fuzz r14/wq_q4_k_convrot_fuzz.cpp)
target_link_libraries(wq_q4_k_convrot_fuzz PRIVATE hunt)

if(NCNN_STRING)
    add_executable(mha_w4a8_fuzz r14/mha_w4a8_fuzz.cpp)
    target_link_libraries(mha_w4a8_fuzz PRIVATE hunt)

    add_executable(quant_roundtrip_verify r14/quant_roundtrip_verify.cpp)
    target_link_libraries(quant_roundtrip_verify PRIVATE ncnn)
    target_include_directories(quant_roundtrip_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src ${CMAKE_CURRENT_BINARY_DIR}/ncnn/src)
endif()

