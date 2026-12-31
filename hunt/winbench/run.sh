#!/usr/bin/env bash
# hunt in WSL (gcc, cpu only): layer sweeps per x86 ISA profile, optionally under ASan+UBSan,
# the modelwriter round trip, and a fuzz loop over the model loaders. Called by win-bench
# suites/ncnn/hunt-wsl.sh (WB_SRC, WB_OUT, WB_JOBS, WB_ARG_*), or by hand on any Linux box.
#
# args (WB_ARG_<NAME>):
#   mode=sweep|mwround|fuzz|all   default sweep
#   san=0|address,undefined       sanitizer build (default 0)
#   specs= only= isa= cpu= dump= seed= timeout=   as in run.ps1
#   fuzz_runs=N (default 200000)  fuzz_forward=0|1  fuzz_format=text|bin
#   cc=gcc|clang                  compiler (clang + mode=fuzz builds a libFuzzer target)
#   patch64=<base64 git diff>     applied to the source before building
#   poison=nan,rand               layersweep --poison (patches/poison_malloc.patch is always applied)
#   extra=<args>                  extra layersweep args, ';' separated
#   mwargs=<args>                 extra mwround args, ';' separated
#   pairwise=1                    cpu configs per isa from tools/pairwise.py (see run.ps1)
set -euo pipefail

src="$WB_SRC"
out="$WB_OUT"
hunt="$src/hunt"
raw="$out/raw"
mkdir -p "$raw"

mode="${WB_ARG_MODE:-sweep}"
san="${WB_ARG_SAN:-0}"
IFS=',' read -r -a spec_names <<< "${WB_ARG_SPECS:-llm,conv,misc,dispatch}"
IFS=',' read -r -a isa <<< "${WB_ARG_ISA:-full,avx2,sse2}"
cpu="${WB_ARG_CPU:-c32,c32p0,c32-t3,c32-t12,cbf16,cbf16p0,c16s}"
dump="${WB_ARG_DUMP:-}"
seed="${WB_ARG_SEED:-1}"
timeout_s="${WB_ARG_TIMEOUT:-7200}"
cc="${WB_ARG_CC:-gcc}"
specs=()
for s in "${spec_names[@]}"; do specs+=("$hunt/specs/$s.spec"); done
only=()
if [ -n "${WB_ARG_ONLY:-}" ]; then
  IFS=';' read -r -a parts <<< "$WB_ARG_ONLY"
  for p in "${parts[@]}"; do only+=(--only "$p"); done
fi

declare -A profiles=(
  [full]='' [avx512]='avx512vnni,avx512bf16,avx512fp16' [avx2vnni]='avx512'
  [avx2]='avx512,avxvnni,avxneconvert' [avx]='avx2' [sse2]='avx'
)

# ---------------------------------------------------------------- build
patched=(src/cpu.cpp src/allocator.h src/allocator.cpp)
git -C "$src" checkout -- "${patched[@]}"
git -C "$src" apply --ignore-whitespace "$hunt/patches/cpu_mask.patch"
git -C "$src" apply --ignore-whitespace "$hunt/patches/poison_malloc.patch"
if [ -n "${WB_ARG_PATCH64:-}" ]; then
  echo "$WB_ARG_PATCH64" | base64 -d > "$out/applied.patch"
  while read -r _ _ f; do patched+=("$f"); done < <(git -C "$src" apply --numstat "$out/applied.patch")
  git -C "$src" apply --ignore-whitespace "$out/applied.patch"
  echo "applied patch64 to: ${patched[*]}"
fi
restore() { git -C "$src" checkout -- "${patched[@]}" || true; }
trap restore EXIT

tag="$cc"
if [ "$san" != 0 ]; then tag="$cc-san"; fi
build="$src/build-wb/hunt-$tag"
fuzzkind=driver
if [ "$cc" = clang ]; then
  export CC=clang CXX=clang++
  if [ "$mode" = fuzz ]; then fuzzkind=libfuzzer; fi
fi
sanflag=()
if [ "$san" != 0 ]; then sanflag=(-DHUNT_SANITIZE="$san"); fi
cmake -S "$hunt" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNCNN_VULKAN=OFF -DNCNN_OPENMP=ON \
  -DHUNT_FUZZ="$fuzzkind" "${sanflag[@]}" \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
targets=(layersweep mwround)
if [ "$mode" = fuzz ] || [ "$mode" = all ]; then targets+=(fuzz_net); fi
cmake --build "$build" -j "$WB_JOBS" --target "${targets[@]}"
restore
trap - EXIT

export ASAN_OPTIONS="${ASAN_OPTIONS:-detect_leaks=0:abort_on_error=1:allocator_may_return_null=1}"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:-print_stacktrace=1:halt_on_error=1}"

# ---------------------------------------------------------------- run with crash restarts
run_sweep() { # label exe mask args...
  local label="$1" exe="$2" mask="$3"; shift 3
  local file="$raw/$label.txt" start=0 attempt rc last part="$raw/$label.part.txt"
  : > "$file"
  for attempt in $(seq 1 300); do
    rc=0
    NCNN_CPU_MASK="$mask" timeout "$timeout_s" "$exe" "$@" --start "$start" > "$part" 2> "$raw/$label.err.txt" || rc=$?
    cat "$part" >> "$file"
    if grep -q $'^DONE\t' "$part"; then break; fi
    last="$(grep -o $'^CASE\t[0-9]*' "$part" | tail -n 1 | cut -f2 || true)"
    if [ -z "$last" ]; then printf 'CRASH\t%s\texit=%s\tbefore any case\n' "$label" "$rc" >> "$file"; break; fi
    printf 'CRASH\t%s\texit=%s\tcase=%s\n' "$label" "$rc" "$last" >> "$file"
    # keep the sanitizer report next to the crash
    grep -E '^(==[0-9]+==|SUMMARY:|.*runtime error:|    #[0-9]+ )' "$raw/$label.err.txt" | head -n 40 | sed 's/^/SAN\t/' >> "$file" || true
    cp "$raw/$label.err.txt" "$raw/$label.crash$attempt.txt"
    echo "$label crashed (exit $rc) in case $last, restarting after it"
    start=$((last + 1))
  done
  labels+=("$label=$file")
}

labels=()
if [ "$mode" = sweep ] || [ "$mode" = all ]; then
  for p in "${isa[@]}"; do
    c="$cpu"
    if [ "${WB_ARG_PAIRWISE:-0}" != 0 ]; then
      c="$(python3 "$hunt/tools/pairwise.py" cpu --isa "$(IFS=,; echo "${isa[*]}")" | awk -F'\t' -v p="$p" '$1 == p { print $2 }')"
    fi
    a=(--cpu "$c" --gpu none --seed "$seed")
    [ -n "${WB_ARG_POISON:-}" ] && a+=(--poison "$WB_ARG_POISON")
    if [ -n "${WB_ARG_EXTRA:-}" ]; then IFS=';' read -r -a ex <<< "$WB_ARG_EXTRA"; a+=("${ex[@]}"); fi
    [ -n "$dump" ] && a+=(--dump "$raw/dump-$tag-$p.txt" --dump-cfg "$dump")
    run_sweep "$tag-$p" "$build/layersweep" "${profiles[$p]}" "${a[@]}" "${only[@]}" "${specs[@]}"
  done
fi
if [ "$mode" = mwround ] || [ "$mode" = all ]; then
  mw=()
  if [ -n "${WB_ARG_MWARGS:-}" ]; then IFS=';' read -r -a mw <<< "$WB_ARG_MWARGS"; fi
  run_sweep "$tag-mwround" "$build/mwround" '' --keep "$raw" "${mw[@]}" "${only[@]}" "${specs[@]}"
fi
if [ "$mode" = fuzz ] || [ "$mode" = all ]; then
  corpus="$out/corpus"
  crashes="$out/fuzz-crashes"
  mkdir -p "$corpus" "$crashes"
  "$build/mwround" --keep "$raw" --emit-corpus "$corpus" "${only[@]}" "${specs[@]}" > /dev/null 2>&1 || true
  # keep the corpus small: every 7th seed is enough to cover all layer types
  find "$corpus" -name '*.seed' | sort | awk 'NR % 7 != 1' | xargs -r rm -f
  export HUNT_FUZZ_FORWARD="${WB_ARG_FUZZ_FORWARD:-0}" HUNT_FUZZ_FORMAT="${WB_ARG_FUZZ_FORMAT:-text}"
  runs="${WB_ARG_FUZZ_RUNS:-200000}"
  fl="$raw/$tag-fuzz.txt"
  : > "$fl"
  done_runs=0
  for round in $(seq 1 100); do
    [ "$done_runs" -ge "$runs" ] && break
    rc=0
    if [ "$fuzzkind" = libfuzzer ]; then
      timeout "$timeout_s" "$build/fuzz_net" -runs=$((runs - done_runs)) -seed=$((seed + round)) -max_len=262144 \
        -artifact_prefix="$crashes/" "$corpus" > "$raw/fuzz.$round.log" 2>&1 || rc=$?
      done_runs=$runs
    else
      chunk=$(( (runs - done_runs) < 20000 ? (runs - done_runs) : 20000 ))
      timeout "$timeout_s" "$build/fuzz_net" -runs=$chunk -seed=$((seed + round)) -max_len=262144 \
        -crash="$crashes/current.bin" "$corpus" > "$raw/fuzz.$round.log" 2>&1 || rc=$?
      done_runs=$((done_runs + chunk))
    fi
    if [ "$rc" != 0 ]; then
      [ -f "$crashes/current.bin" ] && mv "$crashes/current.bin" "$crashes/crash-$round.bin"
      sig="$(grep -m1 -E 'ERROR: AddressSanitizer|runtime error:|SEGV|ABRT' "$raw/fuzz.$round.log" | cut -c1-200 || true)"
      top="$(grep -m3 -E '^    #[0-9]+ .* in ' "$raw/fuzz.$round.log" | sed 's/.* in //' | paste -sd ' < ' || true)"
      printf 'CRASH\tfuzz\texit=%s\tround=%s\t%s\t%s\n' "$rc" "$round" "$sig" "$top" >> "$fl"
    fi
  done
  printf 'DONE\tfuzz runs=%s\n' "$done_runs" >> "$fl"
  labels+=("$tag-fuzz=$fl")
fi

python3 "$hunt/tools/report.py" "$out/summary.md" "$out/hunt.xml" "$hunt/known.txt" "${labels[@]}"
