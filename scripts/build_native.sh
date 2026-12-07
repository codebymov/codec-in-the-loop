#!/usr/bin/env bash
# Build the native kernel and place the extension module in cil/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
cmake -S "$ROOT/native" -B "$ROOT/build/native" -DCMAKE_BUILD_TYPE=Release \
      -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)" -DPython_EXECUTABLE="$PY" \
      -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$ROOT/cil"
cmake --build "$ROOT/build/native" -j
