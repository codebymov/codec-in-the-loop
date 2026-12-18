#!/usr/bin/env bash
# Nsight Systems traces of the three E0 decode paths, one HEVC stream each, at 256
# and 1024 px. Needs no root: CUDA, NVTX, OS-runtime and NVDEC API tracing only (CPU
# sampling needs perf_event_paranoid <= 2). Outputs cache/trace/*.nsys-rep and
# *.sqlite; then `uv run python scripts/trace_report.py` writes the table and figure.
# Run with the GPU otherwise idle.
set -euo pipefail
cd "$(dirname "$0")/.."
NSYS=${NSYS:-cache/tools/nsys/root/opt/nvidia/nsight-systems/2026.5.2/target-linux-x64/nsys}
OUT=cache/trace
mkdir -p "$OUT"
FRAMES=${FRAMES:-320}
for size in 256 1024; do
  for backend in ${BACKENDS:-nvdec_zero_copy nvdec_roundtrip nvdec_roundtrip_pinned sw_to_gpu nvdec_rgb_prep nvdec_nv12_fused}; do
    name=hevc_${size}_${backend}
    "$NSYS" profile -o "$OUT/$name" --force-overwrite true \
      --trace=cuda,nvtx,osrt,nvvideo --sample=none --cpuctxsw=none --resolve-symbols=false \
      uv run python scripts/trace_decode.py "$backend" "cache/e0/hevc_${size}_stream0.hevc" \
      --size "$size" --frames "$FRAMES" > "$OUT/$name.log" 2>&1
    "$NSYS" export --type sqlite --force-overwrite true -o "$OUT/$name.sqlite" "$OUT/$name.nsys-rep" \
      >> "$OUT/$name.log" 2>&1
    echo "$name done"
  done
done
