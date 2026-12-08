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
scripts/fetch_ffmpeg.sh        # pinned static FFmpeg 8.1 (checksum verified) into cache/tools/
scripts/build_native.sh        # C++ NV12 -> RGB kernel
uv run cil env                 # print the environment manifest
uv run pytest                  # if ROS is sourced: run with PYTHONPATH unset
```

FFmpeg 8.1 is required for NVIDIA driver 570 to 609: FFmpeg 9.x builds use
Video Codec SDK 13.1 headers, which need driver 610 or newer. `docker/Dockerfile`
builds the same environment (not built or tested yet).

## Running

```bash
uv run cil sim --policies random teacher --rollouts 4      # lossless frames + ground truth
uv run cil run configs/experiments/e0_decode.yaml --tiny   # 1 level, 1 codec, 2 bitrates
uv run cil run configs/experiments/e1_rate_quality.yaml --tiny
uv run cil run configs/experiments/e2_rate_physics.yaml --tiny
uv run cil report --tiny                                   # BD-rate, E2 analysis, figures
```

E1 and E2 are measured clip by clip and are resumable: every finished clip is stored
under `cache/<experiment>/_rows/`, a re-run continues where the last one stopped, and
the CSV is assembled in clip order, so it does not depend on `--workers` or on the
number of restarts. `--workers N` measures N clips in parallel (4 fit in 16 GB of GPU
memory; encode speed columns are then taken under load, see `parallel_workers`).
`--gpu-mem-mb M` caps each worker's CuPy memory pool (1536 is the smallest tested value
that fits 1024 px). `--retry-failed` re-runs clips with a failed row, `--fresh` ignores earlier parts,
`--limit-levels N` uses the first N levels. E0 is always serial. `cache` may be a
symlink to a larger disk.

Tiny runs write under `cache/tiny/`. Without `--tiny` the outputs go to the
paths in the config (`results/`, `cache/e1/`). A failed cell stays in the CSV
with `status = failed` and its error, and is listed in the manifest.

## How the measurement is defined

- **Frame rate.** Every level has `dt = 1/60 s` and `frame_skip = 2`; one frame is
  exported per environment step, so clips are 30 fps.
- **Resolution.** Kinetix renders a 1024 px screen at 204 px per world unit with its
  own `downscale` of 4, 2 or 1, giving 256, 512 and 1024 px with identical framing
  (5.02 world units; stock Kinetix shows 5.00). Outlines are 0, 1 and 2 px.
- **Episodes.** The terminal state is rendered; the next frame is the level's
  initial state again (`reset` flag). Velocity and contact never span a reset.
- **Colour.** All RGB/YUV conversion is done by `cil.metrics.colour` (BT.601 limited
  range, box-average chroma downsampling, bilinear upsampling), not by FFmpeg.
  `psnr_y` and `ssim` compare the luma fed to the encoder with the decoded luma;
  `psnr_rgb` compares lossless RGB with the decoded frames converted back to RGB.
- **Estimator.** Nearest-colour classification over the 21 colours the renderer
  produces, mapped to background, neutral, target (green), goal (blue), hazard
  (red) and decoration (outlines, joints, thrusters; ignored). Entities of the
  three roles are matched; only those entirely inside the frame are scored.
  Contact is "target and goal masks within 1 px plus both outlines".
- **Floor.** `colour_class_error` uses the classification of the lossless frame as
  reference, so its floor is zero and no ratio to the floor is reported for it.

## Status (v0.1 in progress)

Run so far: tiny grids only (one level). Nothing is in `results/` yet.

- Hardware encode goes through NVIDIA's `PyNvVideoCodec` by default
  (`--hw-backend pynvvideocodec`); `--hw-backend ffmpeg` uses FFmpeg's NVENC
  encoders. On a test clip the two produce the same bitrate to within 0.1 %.
- Decode for metrics uses NVDEC, with FFmpeg software decode where NVDEC cannot
  (H.264 4:4:4 on the RTX 5060 Ti). The two decoders agree bit-exactly (tested).
- AV1 4:4:4 is rejected by NVENC and is dropped by the capability probe.
- VMAF comes from CPU libvmaf (default model), not the CUDA build named in the E1
  config. An identical clip scores about 98.98, not 100, on this content.
- Software reference encoders are implemented (`cil.codec.ffmpeg.encode(...,
  hardware=False)`) but are not part of the v0.1 grid.
- E0 runs on `x86_dgpu` only; the ARM platforms, the Nsight Systems trace and the
  NEON and CUDA kernels are recorded as not run.

## Licence

MIT. NVIDIA SDK headers and sources are not part of this repository.
