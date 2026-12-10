#!/usr/bin/env bash
# run a hunt probe locally with the same crash restarts as winbench/run.sh:
#   hunt/tools/resume.sh <out.txt> <probe> [args...]
# a probe that dies is restarted after the last CASE it printed; a CRASH line records it
out="$1"; shift
exe="$1"; shift
: > "$out"
start=0
for attempt in $(seq 1 500); do
  part="$out.part"
  rc=0
  "$exe" "$@" --start "$start" > "$part" 2> "$out.err" || rc=$?
  cat "$part" >> "$out"
  if grep -q $'^DONE\t' "$part"; then break; fi
  last="$(grep -o $'^CASE\t[0-9]*' "$part" | tail -n 1 | cut -f2)"
  if [ -z "$last" ]; then printf 'CRASH\tlocal\texit=%s\tbefore any case\n' "$rc" >> "$out"; break; fi
  printf 'CRASH\tlocal\texit=%s\tcase=%s\n' "$rc" "$last" >> "$out"
  start=$((last + 1))
done
rm -f "$out.part"
