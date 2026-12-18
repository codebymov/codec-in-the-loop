#!/usr/bin/env bash
# N2: 1, 2, 4 and 8 HEVC streams at 1024 px, as threads in one process and as
# processes, three repeats each (results/n2_streams.jsonl), then one Nsight Systems
# trace of 4 streams in each mode (cache/trace/streams_4_<mode>.{nsys-rep,sqlite}).
# Run with the GPU otherwise idle.
set -euo pipefail
cd "$(dirname "$0")/.."
NSYS=${NSYS:-cache/tools/nsys/root/opt/nvidia/nsight-systems/2026.5.2/target-linux-x64/nsys}
FRAMES=${FRAMES:-6000}
OUT=results/n2_streams.jsonl
mkdir -p cache/trace
: > "$OUT"
for rep in 1 2 3; do
  for n in 1 2 4 8; do
    for mode in threads processes; do
      uv run python scripts/trace_streams.py --streams "$n" --mode "$mode" --frames "$FRAMES" >> "$OUT"
      echo "rep $rep, $n streams, $mode done"
    done
  done
done
for mode in threads processes; do
  name=cache/trace/streams_4_$mode
  "$NSYS" profile -o "$name" --force-overwrite true --trace=cuda,nvtx,osrt,nvvideo \
    --sample=none --cpuctxsw=none --resolve-symbols=false \
    uv run python scripts/trace_streams.py --streams 4 --mode "$mode" --frames 1500 > "$name.log" 2>&1
  "$NSYS" export --type sqlite --force-overwrite true -o "$name.sqlite" "$name.nsys-rep" >> "$name.log" 2>&1
  echo "trace $mode done"
done
