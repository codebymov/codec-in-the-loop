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

## Results (v0.1: E1 and E2 on `grid_v01`)

One machine: RTX 5060 Ti, driver 580.196.07, FFmpeg n8.1.4, NVENC through
PyNvVideoCodec 2.2.4. 592 clips (74 levels x 4 rollouts x random and teacher
policy, 256 frames at 30 fps). 120 of 144 cells ran; the 24 AV1 4:4:4 cells were
dropped by the capability probe. E1 has 71,040 rows and E2 70,760, none failed.
Everything below is read from the files in `results/`; intervals are 95 %
bootstrap intervals over clips. Hypothesis statuses in `HYPOTHESES.md` have not
been set yet. **E0 has not been run**, so H0 and H1 are untested.

**The rate grid did not take effect as designed.** With VBR at preset P4 the
encoders do not spend the bits this content is offered: at 1024 px the actual
rate stays below about 0.03 bpp for every target up to 0.40, and at 256 px below
about 0.10. Quality is near-lossless in most cells (median VMAF 97.6, where an
identical clip scores about 99). Per-clip rate-quality curves are therefore
often not monotonic, and BD-rate is undefined for those clips; `e1_bd_rate.csv`
gives the count for every comparison.

**H2, AV1 against HEVC (BD-rate on PSNR-Y, 4:2:0).**

| GOP, resolution | BD-rate | 95 % interval | clips with a defined curve |
|---|---|---|---|
| IPPP, 256 px | -29.5 % | -30.4 to -28.5 | 404 of 592 |
| B-frames, 256 px | -18.2 % | -19.2 to -17.2 | 388 |
| B-frames, 1024 px | -11.1 % | -12.7 to -9.7 | 374 |
| IPPP, 1024 px | -1.8 % | -6.0 to +2.8 | 172 |

**H2, B-frames against IPPP.** Between -13.4 % (HEVC 4:2:0, 256 px) and +20.8 %
(H.264 4:4:4, 1024 px). The predicted -15 % is not reached in any of the ten
conditions; six are worse than -5 %.

**H3, VMAF and physics.** Spearman correlation with relative position error is
-0.165 for VMAF, -0.063 for PSNR-Y and -0.076 for SSIM (n = 69,600): all weak,
and VMAF is the strongest, not the weakest. 29 of the 60 cells at 256 px have
mean VMAF >= 80 while colour-class error exceeds 1 % or contact timing error
exceeds one frame. 11 of them meet the colour criterion; the other 18 meet only
the contact criterion, which is not monotonic in bitrate and should be read with
care.

**H4, chroma subsampling.** At 256 px, 4:2:0 misclassifies more entity pixels
than 4:4:4 at five of six target rates (0.41 % against 0.0015 % at 0.10 bpp) and
stays at 0.41 % however many bits are offered; at 0.01 bpp the two do not differ
(2.9 % and 3.2 %). At 1024 px both are below 0.1 %, though the intervals still
separate at five of six rates (0.036 % against about zero). 4:2:0 at 256 px also
holds position error at 1.2 times its floor at every rate.

![Colour-class error for 4:2:0 and 4:4:4](results/fig_chroma_colour_error.png)

**H5, velocity against position.** Not decided by this grid. At 256 px and
0.01 bpp, velocity error rises to 1.3 to 1.7 times its floor and position error
to 1.1 to 1.4 times: velocity degrades more, but neither reaches the registered
factor of two at any grid step. At 1024 px neither exceeds 1.07 times its floor.

![Position error against VMAF and PSNR-Y](results/fig_vmaf_vs_physics.png)

### Known problems with these results

- **Level filter.** `separable_only` is decided per resolution on the lossless
  frame at t = 0. Three levels (`l/h5_flappy_bird`, `l/hard_cartpole_thrust`,
  `l/hard_cartpole_wheels`) merge same-role entities at 256 px but not at
  1024 px, so their 256 px rows (24 clips, 1,464 rows) are not in E2. A first
  E2 run decided the filter at 1024 px only and kept them; on
  `l/h5_flappy_bird` the estimator was then wrong by 52 px on lossless frames,
  which produced an apparent H5 crossing. The other 70,760 rows are identical
  in both runs.
- **Encode speed.** `encode_fps` and `encode_latency_ms_p50` were measured with
  four clips sharing the GPU (`parallel_workers`); they are not idle-GPU figures.
- **Provenance.** The E1 manifest records commit `2e3c4ca` and the E2 manifest
  `31f235b`, both with uncommitted files present. 568 E2 clips were measured at
  `2e3c4ca` and reused; the 24 affected clips were re-measured at `31f235b`. The first 40 E1 clips ran at `238a7b5`; later E1 clips ran
  while E2 code was being edited. The E1 measurement path was not changed by
  those edits, but there is no single commit for all E1 rows.
- **VMAF** is CPU libvmaf, not the CUDA build named in the config.

## Status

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
