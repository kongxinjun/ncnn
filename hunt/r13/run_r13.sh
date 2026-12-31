#!/usr/bin/env bash
set -euo pipefail

# One-shot driver for Round 13 test suites (macOS / Linux)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="${1:-/tmp/r13_out}"
mkdir -p "$OUT"

export NCNN_VULKAN_DRIVER="${NCNN_VULKAN_DRIVER:-/opt/homebrew/lib/libMoltenVK.dylib}"
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || nproc || echo 8)"

echo "=== [1/3] Build Release + Vulkan ==="
cmake -S "$ROOT/hunt" -B "$OUT/build-rel" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DNCNN_VULKAN=ON -DNCNN_SYSTEM_GLSLANG=ON \
    -DNCNN_OPENMP=ON \
    -DOpenMP_C_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include" \
    -DOpenMP_CXX_FLAGS="-Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include" \
    -DOpenMP_C_LIB_NAMES="omp" -DOpenMP_CXX_LIB_NAMES="omp" \
    -DOpenMP_omp_LIBRARY="/opt/homebrew/opt/libomp/lib/libomp.dylib" \
    -DHUNT_FUZZ=off
ninja -C "$OUT/build-rel" -j"$JOBS" q8_0_dit_fuzz graph_sm_fuzz layersweep

echo "=== [2/3] Build ASan + UBSan (CPU + Vulkan) ==="
cmake -S "$ROOT/hunt" -B "$OUT/build-asan" -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DNCNN_VULKAN=ON -DNCNN_SYSTEM_GLSLANG=ON \
    -DNCNN_OPENMP=OFF \
    -DHUNT_SANITIZE="address,undefined" \
    -DHUNT_FUZZ=off
ninja -C "$OUT/build-asan" -j"$JOBS" modelbin_fuzz runtime_pixel_fuzz graph_sm_fuzz q8_0_dit_fuzz tsan_stress

echo "=== [3/3] Build TSan (CPU) ==="
cmake -S "$ROOT/hunt" -B "$OUT/build-tsan" -G Ninja \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DNCNN_VULKAN=OFF -DNCNN_OPENMP=OFF \
    -DHUNT_SANITIZE="thread" \
    -DHUNT_FUZZ=off
ninja -C "$OUT/build-tsan" -j"$JOBS" tsan_stress

echo "=== Running R13 Suites ==="
"$OUT/build-asan/modelbin_fuzz" | tee "$OUT/modelbin_fuzz.log"
"$OUT/build-asan/runtime_pixel_fuzz" | tee "$OUT/runtime_pixel_fuzz.log"
"$OUT/build-tsan/tsan_stress" --no-gpu | tee "$OUT/tsan_stress_cpu.log"
"$OUT/build-asan/tsan_stress" | tee "$OUT/tsan_stress_vk_asan.log"
"$OUT/build-rel/q8_0_dit_fuzz" --gpu-device any | tee "$OUT/q8_0_dit_fuzz.log"
"$OUT/build-rel/graph_sm_fuzz" --gpu-device any | tee "$OUT/graph_sm_fuzz.log"
"$OUT/build-rel/layersweep" --gpu-device any \
    --cpu c32,c32p0,c16s,c16sa,cbf16 \
    --gpu g32,g16p,g16s,g16sa,gbf16,g16sa-sg0,g16sa-shm0 \
    --poison nan "$ROOT/hunt/r13/specs/r13_edge.spec" | tee "$OUT/r13_edge.log"
