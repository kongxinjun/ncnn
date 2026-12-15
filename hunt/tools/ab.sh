#!/bin/bash
# ab.sh: interleaved A/B timing of two builds of the hunt probes (base, then fix, R rounds).
#   ab.sh <base build dir> <fix build dir> <rounds> <out prefix> <probe> <args...>
# probe is layersweep (TIME lines) or vkprof (NET lines); each round runs base then fix with the
# same args, outputs go to <out prefix>.<base|fix>.<round>.txt; tools/abreport.py summarizes them.
set -u
base=$1; fix=$2; rounds=$3; out=$4; probe=$5; shift 5
for r in $(seq 1 "$rounds"); do
  for side in base fix; do
    dir=$base; [ "$side" = fix ] && dir=$fix
    "$dir/$probe" "$@" > "$out.$side.$r.txt" 2>/dev/null
  done
done
