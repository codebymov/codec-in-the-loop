# codec-in-the-loop

A benchmark that measures what hardware video coding (NVENC/NVDEC: H.264, HEVC,
AV1) does to physics content. Frames and exact ground truth (positions,
velocities, contacts, object roles) come from the public
[Kinetix](https://github.com/FLAIROx/Kinetix) 2D physics simulator.

Status: v0.1 in progress. No results are published yet.

- `HYPOTHESES.md`: pre-registered hypotheses and falsification thresholds.
- `configs/`: experiment and codec configurations (the specification).
- `cil/`: the Python package (`sim`, `codec`, `metrics`, `report`).
- `native/`: C++ colour-conversion kernel with a Python binding.
- `results/`: CSVs and run manifests. Every number comes from a real run.
- `cache/`: videos, bitstreams and tools. Not committed.

## Setup

```bash
uv sync --extra sim --extra gpu
scripts/fetch_ffmpeg.sh        # pinned static FFmpeg 8.1 with NVENC/NVDEC and libvmaf
uv run cil env                 # print the environment manifest
uv run pytest
```

FFmpeg 8.1 is required for NVIDIA driver 570 to 609: FFmpeg 9.x builds use
Video Codec SDK 13.1 headers, which need driver 610 or newer.

## Running

```bash
uv run cil run configs/experiments/e0_decode.yaml --tiny
```

## Licence

MIT. NVIDIA SDK headers and sources are not part of this repository.
