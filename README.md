# codec-in-the-loop

What does hardware video coding (NVENC and NVDEC: H.264, HEVC, AV1) do to the
frames that robot learning runs on? This benchmark measures it in three settings:

- **Physics.** Clips from the [Kinetix](https://github.com/FLAIROx/Kinetix)
  2D simulator, with exact ground truth. Experiments E1 and E2.
- **Closed-loop control.** Two frozen public robot policies,
  `lerobot/diffusion_pusht` (PushT) and `lerobot/smolvla_libero` (LIBERO).
  Every camera frame a policy sees is encoded and decoded first. Experiments
  P1, P2 and X3.
- **Data loading.** Decoding straight to GPU tensors, and random access during
  training. Experiments E0 and R2.

Every prediction was registered in `HYPOTHESES.md` before the run that tests
it, with a threshold at which it counts as falsified. Some were falsified, and
they are reported as such.

Status: v0.1, all planned runs complete (2026-12-17). The runs used one
machine (RTX 5060 Ti, driver 580, FFmpeg 8.1) and include 23,000 policy
episodes and about 89,000 coded clip measurements.

![Policy success against rate and PSNR, PushT and LIBERO](results/fig_overview_policies.png)

*Each point is one codec at one QP, from 500 episodes, as a percentage of the
same benchmark's success with untouched frames (LIBERO 84.8 %, PushT 57.5 %
pooled over two runs). The same codecs and the same QPs leave SmolVLA on
LIBERO untouched, but take the PushT diffusion policy from 100 % to 3 to 8 %.
With 4:4:4 chroma, PushT keeps its full success at the mildest settings.*

## Findings

1. **Whether compression hurts a policy depends on the policy and the task, not
   on the frame quality.** At about 28 dB RGB PSNR and 0.01 to 0.03 bits per
   pixel, SmolVLA on LIBERO still succeeds 85 to 87 % of the time, against
   84.8 % untouched. At the same QP the PushT policy falls from 58.6 % to 2 to
   5 %, and at QP 28 it already loses 17 points. Two registered predictions
   failed on this: P1a (PushT is unharmed at moderate QP) and P2b (the harshest
   QP breaks LIBERO). [P1](#results-p1-a-hardware-codec-in-front-of-a-robot-policy-pusht),
   [P2](#results-p2-the-same-codecs-in-front-of-smolvla-libero)
2. **At small frames, the first thing lost is colour.** A 4:2:0 round trip with
   no codec at all costs PushT (96 px) 7.2 points (2.8 to 11.6). HEVC 4:4:4
   recovers 6 to 9 points at every QP tested, and at QP 16 and 22 it matches
   the untouched run. Kinetix at 256 px shows the same thing in the physics
   measurement: under 4:2:0 the error in entity colour classification stays at
   0.41 % however many bits are spent, against 0.0015 % for 4:4:4. At 360 px
   (LIBERO) and 1024 px (Kinetix) the chroma format makes no measurable
   difference.
3. **Image-quality metrics are weak proxies for what a downstream model needs.**
   Over about 70,000 coded Kinetix clips, the Spearman correlation of VMAF with
   the error in recovered position is only -0.10 to -0.17, and that of PSNR is
   weaker still. At 256 px, 29 to 36 of 60 cells score VMAF 80 or higher while
   a physics criterion fails. Across policies, the same PSNR means opposite
   outcomes (finding 1).
4. **AV1 gives the most for each bit.** On the constant-QP grid it needs 25 to
   26 % fewer bits than HEVC for the same PSNR-Y (BD-rate). On PushT it keeps
   the most success per bit.
5. **Hardware decode pays off at large frames and for data you seek in.** At
   1024 px, NVDEC decoding straight into a GPU tensor gives 5.0 to 6.6 times
   the throughput of software decode. When frames are copied back through host
   memory, the copies take 65 to 93 % of the time. At 256 px with several
   streams, software decode is faster. For sampling random frames during
   training, a keyframe every 8 frames gives 12.5 times the throughput of one
   every 250 frames, for 1.7 times the bits.
6. **Coding cost in the control loop is small.** Encoding took 0.2 to 0.4 ms
   and decoding 0.8 to 2.2 ms per frame, against about 150 ms for one PushT
   step of 8 environments and the policy.

## Recommended settings (this machine and these workloads)

| Situation | Setting | Evidence |
|---|---|---|
| Streaming small camera frames (around 100 px) to a policy | HEVC 4:4:4 at QP 22 or below; avoid 4:2:0 | X3 |
| Streaming 360 px frames to a SmolVLA-like policy | AV1 4:2:0 even at QP 224 (about 0.011 bpp, or about 30 kbit/s per camera at 20 fps), after checking with that policy | P2 |
| Any new policy | Measure closed-loop success before choosing a QP; do not set it from PSNR or VMAF | P1 against P2; H3 |
| Training data, random single frames or 16-frame clips | Keyframe every 8 frames; NVDEC from 1024 px up, CPU decode at 256 px | R2 |
| Training data, read sequentially | Long keyframe interval (250) | R2 |
| Storage and transmission | AV1 where it can be decoded; no B-frames at constant QP | E1 (H2) |

## Kinetix, PushT and LIBERO compared

| | Kinetix (E1, E2) | PushT (P1, X3) | LIBERO (P2) |
|---|---|---|---|
| What is measured | Position, velocity and contact recovered from coded frames by a fixed estimator, against the simulator's ground truth | Closed-loop success of a diffusion policy | Closed-loop success of a vision-language-action policy (SmolVLA) |
| Frames | 256, 512 and 1024 px at 30 fps, coded as clips after the run | One camera at 96 px, 10 fps, coded live | Two cameras at 360 px, 20 fps, coded live |
| Does an error feed back? | No | Yes | Yes |
| At the harshest QP | Errors mostly stay below twice the lossless floor; 3 of 20 configurations at 256 px pass it | Success 58.6 % falls to 2 to 5 % | No change (85 to 87 %) |
| 4:2:0 alone | Colour-class error stays at 0.41 % at 256 px; nothing at 1024 px | -7.2 points | No change |

What carries over between the three:

- **Frame size is the strongest common factor.** Damage from both quantisation
  and chroma subsampling shows up at 96 px and 256 px and fades by 360 px and
  1024 px. One explanation fits all three: at the same QP, a small frame loses
  a larger share of the pixels that carry the task (the T-block's edge in
  PushT, outlines and small entities in Kinetix).
- **An open-loop measurement understates closed-loop harm.** At comparable
  QPs, Kinetix position and velocity errors mostly stay below twice their
  lossless floor, but the PushT
  policy loses most of its success. A small per-frame error that feeds back
  through the policy builds up over an episode of 300 steps.
- **A large pretrained policy tolerates much more.** SmolVLA is built on a
  pretrained vision-language model and sees two views. It ignores damage the
  96 px PushT policy cannot. This is a hypothesis, not a result: policy, frame
  size and task all differ between PushT and LIBERO. PushT rendered at 360 px,
  or LIBERO reduced to 96 px, would separate them.

## Lessons from running it

- **A VBR rate grid does not spread on synthetic content.** At preset P4,
  NVENC stayed below about 0.03 bpp at 1024 px for every target up to 0.40. The grid was
  re-registered as constant QP, and labelled as not blind.
- **NVENC and NVDEC limits found on this GPU:**
  - Encoding needs at least 160 px (H.264) or 144 px (HEVC, AV1), so PushT's
    96 px frames are padded.
  - At most 8 encoder sessions run at once.
  - There is no AV1 4:4:4 encode.
  - H.264 4:4:4 does not decode on NVDEC through FFmpeg.
  - The AV1 hardware decoder fails with "Invalid argument" unless its width,
    height and pixel format are set before the first packet.
- **`ffmpeg -c copy` of a raw B-frame stream into MP4 silently breaks seeking.**
  The hardware loader returned the right frame at only 31 to 37 of 45
  positions. R2 therefore encodes straight to MP4.
- **Episodes are not reproducible run to run.** In LeRobot evaluation, two
  stock runs with the same seeds differed in success for 3 of 8 episodes, so
  every condition is compared as an independent sample of 500 episodes. The
  untouched PushT run, repeated, gave 58.6 % and then 56.4 %.
- **Simulator workers set the batch size.** With 50 parallel PushT
  environments at about 1 GB each, the run was killed for running out of
  memory. The sweeps use 4 to 8 environments, which also stays within the
  limit of 8 encoder sessions.

## Limitations

One GPU model and driver; only simulators; constant QP with no network, rate
control or packet loss; one run of each condition; one LIBERO suite
(`libero_spatial`). The PushT baseline (58.6 %) is below its model card's
65.4 %, and the cause was not found. Every comparison is therefore made against
the untouched run of the same sweep. The E0 multi-stream design (one CUDA
context per process), the ARM platforms and the profiler traces are recorded as
not run.

## Repository layout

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
uv run cil run configs/experiments/r2_random_access.yaml --tiny
uv run cil report --experiment r2 --tiny                   # R2 figure
```

E1 and E2 are measured clip by clip and are resumable: every finished clip is stored
under `cache/<experiment>/_rows/`, a re-run continues where the last one stopped, and
the CSV is assembled in clip order, so it does not depend on `--workers` or on the
number of restarts. `--workers N` measures N clips in parallel (4 fit in 16 GB of GPU
memory; encode speed columns are then taken under load, see `parallel_workers`).
`--gpu-mem-mb M` caps each worker's CuPy memory pool (1536 is the smallest tested value
that fits 1024 px). `--retry-failed` re-runs clips with a failed row, `--fresh` ignores earlier parts,
`--limit-levels N` uses the first N levels. `--limit-rollouts N` uses the first N
rollouts per level and policy. `--grid grid_v01_qp` runs E1, E2 and the report on the
constant-QP grid; its outputs go to `results/constqp/`. E0 is always serial. `cache` may be a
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
bootstrap intervals over clips. E0 is reported in its own section below.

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
exceeds one frame. 10 of them meet the colour criterion (and the contact one);
the other 19 meet only the contact criterion, which is not monotonic in bitrate
and should be read with care. Contact timing is defined only where the simulator
and the estimator both see a contact: 137 to 142 of 568 clips in those 19 cells.
On lossless 256 px frames the timing error is already 0.75 frames (142 clips),
and the share of episodes without a simulator contact in which the estimator
still detects one rises from 1.4 % on lossless frames to 16.8 % on coded ones.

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

## Results (v0.1: E0 decode-to-tensor throughput)

Same machine, idle apart from the desktop. 81 cells x 5 repeats, 405 rows, none
failed. Each stream decodes 32 clips (the first 16 levels x 2 random rollouts,
8,192 frames, the first 64 discarded) instead of all 74 levels, to keep the run
to about two hours. Numbers are means over the five repeats, in frames per
second summed over streams (`results/e0_decode.csv`).

| Cell | Codec | Software decode | NVDEC round trip | NVDEC zero copy | Zero copy / software |
|---|---|---|---|---|---|
| 256 px, 1 stream | H.264 | 12,864 | 7,540 | 18,814 | 1.46 |
| | HEVC | 12,750 | 7,715 | 14,153 | 1.11 |
| | AV1 | 11,219 | 6,543 | 17,928 | 1.60 |
| 256 px, 4 streams | H.264 | 19,638 | 6,591 | 6,807 | 0.35 |
| 1024 px, 4 streams | H.264 | 887 | 1,504 | 5,789 | 6.53 |
| | HEVC | 876 | 1,495 | 4,421 | 5.05 |
| | AV1 | 862 | 1,501 | 4,340 | 5.04 |
| 1024 px, 12 streams | H.264 | 872 | 1,480 | 5,755 | 6.60 |
| | HEVC | 870 | 1,469 | 4,395 | 5.05 |
| | AV1 | 823 | 1,471 | 4,311 | 5.24 |

**H0.** At 1024 px with 4 or 12 streams, NVDEC to a GPU tensor delivers 5.0 to
6.6 times the software path (predicted: at least 3). At 256 px with one stream
the ratio is 1.46 (H.264), 1.11 (HEVC) and 1.60 (AV1) (predicted: below 1.5;
falsified above 2.5). At 256 px with 4 or 12 streams the hardware path is
slower than software, at 0.35 to 0.47 times its throughput.

**H1.** On the round-trip path at 1024 px, the two copies take 90 to 93 % of the
measured time (predicted: at least 30 %). A second estimate that does not rely
on the timer, one minus round-trip throughput over zero-copy throughput, gives
65 to 83 %.

Limits of this run:

- Every stream is its own process with its own CUDA context, and the GPU
  time-slices between contexts. Throughput does not grow with the number of
  streams (zero copy at 256 px falls from about 19,000 to 6,800 frames per
  second from 1 to 4 streams; software at 1024 px stays near 870). The stream
  axis therefore measures this harness design as much as the decoders. A
  single-process, multi-decoder variant has not been measured.
- The timed copy on the round-trip path can include time spent waiting for the
  decoder, which is why the two H1 estimates differ.
- `latency_ms_p50` and `latency_ms_p99` are intervals between completed frames
  over each stream's whole measured span, not per-frame decode latency, and
  cover a different window from the throughput. With one stream every backend
  measured the same 8,128 frames.
- In the fastest cells the measured window is under half a second, so
  utilisation and power there rest on about four `nvidia-smi` samples.
- X2: the single-thread AVX2 NV12-to-RGB kernel runs at about 4,400 megapixels
  per second against 500 for the scalar one (`results/e0_kernels.csv`). NEON and
  CUDA kernels, the ARM platforms (X1) and the Nsight Systems trace were not run.
- The manifest marks the tree as dirty only because the result files were
  written before it; the code is commit `179fe2a`.

## Results (constant-QP grid, E1 and E2)

Registered on 2026-12-11 after the VBR results were seen, so this is not a blind
test (see `HYPOTHESES.md`, conventions). `grid_v01_qp`: the same codecs, GOPs,
chroma formats and resolutions, with six constant-QP steps per codec in place of
the six bpp targets. 148 clips (74 levels x random and teacher policy, first
rollout only). 120 of 144 cells ran (AV1 4:4:4 dropped as before); E1 has 17,760
rows and E2 17,690, none failed. Files are in `results/constqp/`.

**The rate axis now spreads.** Median measured rate runs from 0.059 to 0.007 bpp
at 256 px and from 0.018 to 0.002 bpp at 1024 px, median PSNR-Y from about 69 to
34 dB and median VMAF from 97.8 to 74.3. Rates above about 0.1 bpp remain out of
reach: the content does not need them.

**H2, AV1 against HEVC** (BD-rate on PSNR-Y, 4:2:0; negative means AV1 needs
fewer bits):

| Condition | Mean | 95 % interval | Clips with a defined curve |
|---|---|---|---|
| IPPP, 256 px | -25.6 % | -26.4 to -24.7 | 148 of 148 |
| IPPP, 1024 px | -25.8 % | -27.2 to -24.4 | 144 |
| B-frames, 256 px | -23.2 % | -24.0 to -22.4 | 148 |
| B-frames, 1024 px | -25.2 % | -26.1 to -24.3 | 148 |

**H2, B-frames against IPPP.** B-frames cost more bits in all ten conditions,
from +8.4 % (HEVC 4:2:0, 256 px) to +25.8 % (AV1 4:2:0, 1024 px). On this grid
B-frames are coded at the same QP as I and P frames, without the usual QP
offset, which works against them; this is a property of the registered grid, not
only of the encoders.

**H.264 curves are often not monotonic.** In 16 to 29 of 148 clips per
condition, a lower QP did not give a higher PSNR-Y, so the BD-rate is undefined
for those clips. Not investigated yet.

**H3.** Spearman correlation with relative position error is -0.102 for VMAF,
-0.065 for PSNR-Y and -0.098 for SSIM (n = 17,400). At 256 px, 36 of 60 cells
have mean VMAF >= 80 with a physics criterion exceeded: 18 on colour-class error
(and contact timing), 18 on contact timing only. Eight cells have mean VMAF
below 80.

**H4, at equal measured bpp** (interpolated per clip, codec and GOP; a point is
used only where both formats cover it):

| Resolution | bpp | 4:2:0 | 4:4:4 | Clips | Intervals separate |
|---|---|---|---|---|---|
| 256 px | 0.005 | 10.1 % | 9.6 % | 14 | no |
| 256 px | 0.01 | 5.5 % | 5.4 % | 135 | no |
| 256 px | 0.02 | 2.1 % | 1.6 % | 132 | no |
| 256 px | 0.05 | 0.57 % | 0.18 % | 87 | yes |
| 256 px | 0.10 | 0.72 % | 0.07 % | 6 | yes |
| 1024 px | 0.0025 to 0.02 | 0.05 to 0.40 % | 0.03 to 0.50 % | 54 to 132 | no |

At equal rate the chroma format matters only at the upper end of the reachable
range; below about 0.02 bpp the quantiser dominates and the two formats are
indistinguishable.

**H5.** Either metric reaches twice its floor in only 3 of 20 configurations,
all at 256 px and only at the highest QP: AV1 4:2:0 with B-frames (velocity 2.18,
position 1.83), HEVC 4:4:4 with B-frames (both: velocity 2.21, position 4.52) and
HEVC 4:4:4 IPPP (position 3.91, velocity 1.91). Velocity first once, both at the
same step once, position first once. In those cells 1 to 2.5 % of entities are
not found at all, and errors are averaged over the ones that are.

Limits specific to this run: one rollout per level and policy; encode speed was
measured with four clips sharing the GPU; the manifests mark the tree as dirty
only because result files were written before them (code is commit `89b1d95`).

## Results (R2: random-access decode for training)

A training loader does not read video front to back: it asks for random frames
or short clips, and every request has to decode from the previous keyframe.
R2 measures what that costs against what the keyframes cost in storage. The
predictions R2a to R2d were registered in `HYPOTHESES.md` (commit `4a98f40`)
before any timing.

Setup: 32 clips (first 16 levels x 2 random rollouts) joined into 4 videos of
2,048 frames, encoded by FFmpeg's NVENC wrapper straight to MP4 at constant QP
(28 for H.264 and HEVC, 128 for AV1), 4:2:0, at keyframe intervals 1, 2, 8, 30,
60 and 250, with 0 or 3 B-frames. Two loaders, one process each: PyAV seek with
CPU decode and an upload to the GPU, and PyNvVideoCodec `SimpleDecoder` (NVDEC).
Every sample ends as an RGB uint8 tensor on the GPU. 200 single frames or 100
clips of 16 per repeat at fixed positions, 3 repeats, medians below. Run from
commit `dd4bb27`; 360 cells timed, 1,080 rows (`results/r2_random_access.csv`).

![R2: decoded frames per second against stored bits per pixel](results/fig_r2_storage_throughput.png)

Decoded frames per second, H.264 without B-frames (HEVC and AV1 follow the same
shape and are in the CSV):

| Pattern, size | Loader | 1 | 2 | 8 | 30 | 60 | 250 |
|---|---|---|---|---|---|---|---|
| Single frames, 1024 px | hardware | 1,113 | 1,030 | 664 | 292 | 172 | 53 |
| | software | 161 | 167 | 151 | 107 | 79 | 32 |
| 16-frame clips, 1024 px | hardware | 1,411 | 1,978 | 2,759 | 2,333 | 1,710 | 661 |
| | software | 476 | 474 | 462 | 429 | 396 | 264 |
| Sequential, 1024 px | hardware | 1,440 | 2,162 | 3,555 | 4,249 | 4,424 | 4,546 |
| | software | 546 | 544 | 545 | 543 | 540 | 543 |
| Single frames, 256 px | hardware | 2,272 | 1,638 | 1,231 | 661 | 407 | 129 |
| | software | 1,520 | 1,533 | 1,455 | 996 | 694 | 285 |
| 16-frame clips, 256 px | hardware | 3,625 | 4,308 | 6,037 | 5,713 | 4,312 | 1,652 |
| | software | 8,020 | 7,690 | 7,022 | 6,429 | 5,286 | 2,917 |
| Sequential, 256 px | hardware | 3,787 | 4,873 | 8,818 | 10,509 | 10,940 | 11,295 |
| | software | 11,738 | 11,783 | 11,055 | 11,930 | 11,577 | 11,807 |

Stored bits relative to interval 250 (no B-frames, both sizes): interval 60
costs 1.07 to 1.12x, interval 30 1.16 to 1.28x, interval 8 1.6 to 2.1x,
interval 2 3.7 to 5.6x and interval 1 6.2 to 10.0x.

Registered predictions:

| | Prediction | Measured |
|---|---|---|
| R2a | Single frames at 1024 px: interval 250 gives at most 25 % of interval 8 (falsified above 50 %) | 6 to 21 % in all 12 codec, loader and B-frame combinations |
| R2b | The slowdown of 16-frame clips from interval 8 to 250 is under half that of single frames | 0.27 to 0.39 of it in all 12 combinations |
| R2c | Interval 60, no B-frames, single frames: hardware at least 2x software at 1024 px and under 1.5x at 256 px (falsified under 1.2x or over 2.5x) | 1024 px: 2.19x (H.264), 1.77x (HEVC), 1.93x (AV1). 256 px: 0.59x, 0.81x, 1.24x |
| R2d | Interval 1 stores at least 3x the bits of interval 60 (falsified under 2x) | 5.8 to 9.0x |

R2c is met at 256 px and, at 1024 px, by H.264 only; HEVC and AV1 fall between
the predicted 2x and the 1.2x that would falsify it.

What follows for a loader, on this machine and content:

- **Single random frames:** keep the interval short. At 1024 px with H.264 the
  hardware loader at interval 8 gives 12.5 times the rate of interval 250 for
  1.7x the bits. Interval 2 adds another 1.55x in rate for a further 2.3x in
  bits.
- **16-frame clips:** interval 8 is the fastest for the hardware loader, faster
  than intervals 1 and 2. Intra-only video costs both storage and clip
  throughput here.
- **Sequential reading:** use a long interval. Software throughput does not
  depend on it, and hardware throughput falls by a factor of 2.2 to 3.7 from
  interval 250 to interval 1.
- **Loader choice follows frame size, as in E0.** At 1024 px without
  B-frames hardware is faster in every cell (1.5 to 8.4x). At 256 px software is faster for clips and for
  sequential reading with H.264 and HEVC.
- **Three B-frames** change the hardware loader's rate by -24 to +4 % at
  intervals 8 and above, and the software loader's by -10 to +47 %. With them,
  AV1 single frames at interval 250 and 1024 px are level between the loaders
  (31 against 32 per second).

Comparison with published numbers (other hardware and content, so only
direction and ratio are comparable; the published figures are quoted from the
sources listed in `docs/PLAN.md` and were not re-measured):

| Published | Here |
|---|---|
| PyNvVideoCodec application note: random 30-frame segments at 78.4 fps for GOP 30 against 37.3 for GOP 250, a ratio of 2.1 | 16-frame clips, hardware, 1024 px, interval 30 against 250: ratio 3.5 (H.264), 3.6 (HEVC), 3.8 (AV1) |
| TorchCodec: 10 random frames at GOP 600 are faster on CPU (16.8 fps) than CUDA (9.4) | At interval 250 software is faster at 256 px for H.264 (285 against 129) and HEVC; at 1024 px hardware stays ahead (1.5 to 1.8x, no B-frames) |
| LeRobot stores datasets with interval 2 | Interval 2 gives 0.87 to 0.93x the hardware single-frame rate of intra-only at 1024 px for 55 to 59 % of its bits, and costs 3.4 to 5.0x the bits of interval 60 |

Seek correctness was checked before timing: 31 positions per cell, each decoded
frame compared with the lossless source frame and its two neighbours.

- All cells returned the right frame except one flag: AV1, interval 250, 3
  B-frames, 256 px, 1 of 31, on both loaders. That position (frame 1,733) is in
  a still passage: the source frame is identical to the next one and differs
  from the previous by an MSE of 0.14, against a coding error of 10.7. It is a
  limit of the check, not a wrong seek.
- Copying a raw B-frame elementary stream into MP4 (`ffmpeg -c copy`) does give
  wrong frames on seek, without an error: in the check before the run the
  hardware loader returned the right frame in 31 to 37 of 45 positions and
  software decode found 1,022 of 1,024 frames. R2 therefore encodes directly to
  MP4.

Known problems:

- 6 rows are recorded failures: interval 2 with 3 B-frames, all codecs and both
  sizes. NVENC rejects a GOP shorter than the B-frame run; the grid should have
  dropped the combination, as it does for interval 1.
- Interval 2 was added to the grid after R2a to R2d were registered, as an
  exploratory value; no registered prediction uses it.
- One loader process and one machine. Worker scaling, other storage (network
  disks) and a profiler trace are not measured.
- The manifest records `dirty: True` because the CSV is written before the
  manifest; the code tree was clean at `dd4bb27`.

## Results (P1: a hardware codec in front of a robot policy, PushT)

E2 asked whether coded frames still show the right physics. P1 asks the question
that matters to anyone who trains or runs a policy on video: does the policy
still do its task? Every camera frame a frozen policy receives goes through
NVENC and a decoder first, frame by frame as a robot would see it (a keyframe at
the start of the episode, then P-frames, no B-frames, no encoder delay). The
simulator itself never sees a decoded frame. Predictions P1a to P1c were
registered in `HYPOTHESES.md` (commit `b1cbb48`; see the known problems below
for its timing).

Setup: the public `lerobot/diffusion_pusht` policy on `gym-pusht` (96 x 96 px,
10 fps, up to 300 steps), evaluated by LeRobot 0.7.1's own `lerobot-eval`, with
only the images replaced (`cil/policy/`). 500 episodes per condition, seeds
1000 to 1499 in every condition, 8 environments in parallel (the GPU allows 8
NVENC sessions at once). Constant QP at the ladders of E1's constant-QP grid,
preset P4, 4:2:0. NVENC refuses 96 px pictures (its minimum here is 160 px for
H.264 and 144 px for HEVC and AV1), so each frame is placed in a 160 px picture
padded by edge replication and cropped after decoding; rates are bits per
*source* pixel. Two controls: frames untouched, and a 4:2:0 round trip without
any codec. 20 conditions, 10,000 episodes, none failed
(`results/p1_policy_pusht.csv`, per episode in `results/p1_policy_pusht_episodes.csv`).

![P1: PushT success against rate and against PSNR](results/fig_p1_policy_pusht.png)

Task success (95 % Wilson interval). Frames untouched: **58.6 %** (54.2 to 62.8).
4:2:0 round trip without a codec: **50.2 %** (45.8 to 54.6), at 40.8 dB RGB PSNR.

| QP step | H.264 | HEVC | AV1 | Mean RGB PSNR |
|---|---|---|---|---|
| 0 (QP 16; AV1 64) | 52.0 %, 0.172 bpp | 53.8 %, 0.132 bpp | 54.2 %, 0.093 bpp | 39.9 dB |
| 1 (QP 22; AV1 96) | 48.6 %, 0.105 bpp | 49.0 %, 0.101 bpp | 53.2 %, 0.077 bpp | 39.0 dB |
| 2 (QP 28; AV1 128) | 39.6 %, 0.071 bpp | 42.2 %, 0.071 bpp | 43.8 %, 0.061 bpp | 37.3 dB |
| 3 (QP 34; AV1 160) | 23.6 %, 0.048 bpp | 26.8 %, 0.053 bpp | 31.8 %, 0.049 bpp | 34.9 dB |
| 4 (QP 40; AV1 192) | 14.0 %, 0.031 bpp | 13.0 %, 0.036 bpp | 13.2 %, 0.039 bpp | 31.7 dB |
| 5 (QP 46; AV1 224) | 4.8 %, 0.025 bpp | 3.0 %, 0.029 bpp | 1.8 %, 0.030 bpp | 28.3 dB |

Registered predictions ("drop" is the untouched success rate minus the
condition's, in percentage points; pooled over the three codecs at a QP step):

| | Prediction | Measured | Status |
|---|---|---|---|
| P1a | Pooled drop below 5 points at QP steps 0 to 2 (falsified at 10 or more) | 5.3 (0.3 to 10.3), 8.3 (3.3 to 13.3) and 16.7 (11.7 to 21.7) | falsified |
| P1b | Drop of at least 15 points at QP step 5 for every codec (falsified below 5) | 53.8, 55.6 and 56.8 | supported |
| P1c | 4:2:0 round trip alone: drop below 5 points (falsified at 10 or more) | 8.4 (2.2 to 14.6) | inconclusive |

What this says, for this policy and task:

- **Success falls steadily with QP; it is not flat until harsh settings.** The
  expectation in `docs/PLAN.md`, taken from studies of offline training loss
  and action recognition, does not hold for a closed-loop policy on 96 px
  frames. At QP 28, a setting often treated as "good quality", a quarter to a
  third of the successes are lost.
- **Success follows PSNR, whichever the codec.** Against RGB PSNR the three
  codecs lie on one line, from about 53 % at 40 dB to 3 % at 28 dB. Against
  rate they do not: **AV1 keeps the most success per bit**. At about 0.07 to
  0.08 bpp AV1 keeps 53.2 %, where H.264 and HEVC keep 40 to 42 %.
- **At the mildest settings the loss is colour conversion, not coding.** The
  4:2:0 round trip alone already lands at 40.8 dB and 50.2 %, and QP step 0 of
  every codec is level with it (52 to 54 %, 40 dB). The codec adds damage of its
  own from QP 28 (AV1 128) on. Its size is not settled: P1c is inconclusive,
  and the interval of the drop runs from 2 to 15 points (X3, below, narrows it).
- **The cost of coding is small next to the control loop.** NVENC took 0.23
  to 0.26 ms a frame and decode with conversion back to RGB 0.80 to 0.85 ms.
  One step of 8 environments and the policy takes about 150 ms, of which
  coding 8 frames is about 8 ms; a coded condition took 47.4 to 48.8 minutes
  against 46.6 for the 4:2:0 control.

The chroma result is unexpected: the policy was trained on `lerobot/pusht`,
whose images are stored as AV1 4:2:0 video (dataset metadata as of
2026-12-16; the version used for training was not checked). The likely
difference is the conversion: this benchmark converts with BT.601 limited
range, box-average downsampling and bilinear upsampling, which need not match
what the training decoder did.

**Follow-up (X3, exploratory): the loss at mild settings is chroma subsampling.**
X3 was registered after these results were seen (`HYPOTHESES.md`). It adds six
conditions of 500 episodes with the same seeds: a repeat of both controls, a
4:4:4 round trip (colour conversion without subsampling), and HEVC 4:4:4 at
QP 16, 22 and 28. The results are in `results/x3_policy_pusht_chroma.csv`.

| Condition | P1 | X3 | RGB PSNR | bpp |
|---|---|---|---|---|
| Frames untouched | 58.6 % | 56.4 % | | |
| 4:2:0 round trip | 50.2 % | 50.4 % | 40.8 dB | |
| 4:4:4 round trip | | 61.0 % | 65.3 dB | |
| HEVC QP 16 | 53.8 % (4:2:0) | 60.2 % (4:4:4) | 40.2 / 49.3 dB | 0.132 / 0.154 |
| HEVC QP 22 | 49.0 % (4:2:0) | 57.6 % (4:4:4) | 39.4 / 44.5 dB | 0.101 / 0.114 |
| HEVC QP 28 | 42.2 % (4:2:0) | 50.4 % (4:4:4) | 37.8 / 39.7 dB | 0.071 / 0.077 |

Both controls repeat closely: the untouched condition moved by 2.2 points
(-3.9 to 8.3), and the 4:2:0 round trip by 0.2. Pooled over the two runs, the
4:2:0 round trip costs **7.2 points** (2.8 to 11.6) against the untouched
57.5 %. The 4:4:4 round trip costs nothing measurable (-3.5, from -8.8 to 1.8).
At each QP, HEVC 4:4:4 keeps 6.4 to 8.6 points more success than HEVC 4:2:0,
and every interval excludes zero. At QP 16 and 22, 4:4:4 is level with the
untouched condition. The extra chroma planes cost 8 to 17 % more bits.

At similar rates, 4:4:4 is still ahead. HEVC 4:4:4 at QP 22 (0.114 bpp)
reaches 57.6 %, against 53.8 % for HEVC 4:2:0 at QP 16 (0.132 bpp). For a
96 px policy, then, the first thing to change is the chroma format, not the
QP. NVENC encodes HEVC 4:4:4, but not AV1 4:4:4 on this GPU. Its H.264 4:4:4
streams cannot be decoded by NVDEC through FFmpeg here, so HEVC is the
practical choice. These results are exploratory: one policy, one run of each
condition, and a design chosen after the P1 results were seen.

Known problems:

- The untouched condition through the wrapper (58.6 %) matches stock
  `lerobot-eval` at batch size 20 run before the sweep (58.8 %, 294 of 500).
  Both are below the model card's 65.4 % (500 episodes); the cause was not
  found. Every comparison here is against the untouched condition of the same
  run.
- Runs are not reproducible episode by episode: two stock runs with the same
  seeds gave a different success for 3 of 8 episodes and different rewards for
  all 8. Conditions are compared
  as independent samples, and the intervals above assume that.
- `bpp_source` counts the bits of all frames of an episode over the source
  pixels, so the padding NVENC needs is paid for. Rates at 96 px are therefore
  higher than a codec would need for the same content at its native size.
- The sweep was started at 09:24 on 2026-12-15 from the working tree that
  became commit `7fe0161`, and the hypotheses were committed at 09:39, before
  any condition had finished. During the first condition the wrapper gained a
  task name per stream; nothing it measures changed. The manifest records
  `dirty: True` for that reason.
- One policy, one task, one GPU. Stage B (LIBERO, 360 px, two cameras) is below.

## Results (P2: the same codecs in front of SmolVLA, LIBERO)

Stage B repeats P1 with a larger policy, a different benchmark and larger
frames. Predictions P2a to P2c were registered with P1 (commit `b1cbb48`),
before any LIBERO baseline had been measured.

Setup: the public `lerobot/smolvla_libero` policy on the ten `libero_spatial`
tasks, 50 episodes per task (500 per condition), 4 environments in parallel.
The agent view and the wrist camera, both 360 x 360 px at 20 fps, are coded as
two separate streams, so no padding is needed. The QP ladders, preset, GOP
structure and controls are the same as in P1. There were 20 conditions and
10,000 episodes, and none failed (`results/p2_policy_libero.csv`; per-episode
results are in `results/p2_policy_libero_episodes.csv`).

![P2: LIBERO success against rate and against PSNR](results/fig_p2_policy_libero.png)

Task success, with 95 % Wilson intervals. With frames untouched it is
**84.8 %** (81.4 to 87.7); with only the 4:2:0 round trip it is **85.2 %**, at
45.7 dB.

| QP step | H.264 | HEVC | AV1 | Mean RGB PSNR |
|---|---|---|---|---|
| 0 (QP 16; AV1 64) | 85.2 %, 0.323 bpp | 86.4 %, 0.296 bpp | 86.0 %, 0.159 bpp | 42.4 dB |
| 1 (QP 22; AV1 96) | 86.2 %, 0.173 bpp | 85.2 %, 0.161 bpp | 85.4 %, 0.109 bpp | 40.5 dB |
| 2 (QP 28; AV1 128) | 84.6 %, 0.081 bpp | 84.0 %, 0.077 bpp | 84.2 %, 0.062 bpp | 37.8 dB |
| 3 (QP 34; AV1 160) | 85.0 %, 0.036 bpp | 84.2 %, 0.033 bpp | 86.0 %, 0.033 bpp | 34.8 dB |
| 4 (QP 40; AV1 192) | 82.4 %, 0.018 bpp | 82.8 %, 0.016 bpp | 84.8 %, 0.019 bpp | 31.8 dB |
| 5 (QP 46; AV1 224) | 85.8 %, 0.011 bpp | 86.8 %, 0.008 bpp | 85.0 %, 0.011 bpp | 29.0 dB |

| | Prediction | Measured | Status |
|---|---|---|---|
| P2a | Pooled drop below 5 points at QP steps 0 to 2 (falsified at 10 or more) | -1.1 (-4.7 to 2.5), -0.8 (-4.4 to 2.8) and 0.5 (-3.1 to 4.2) | supported |
| P2b | Drop of at least 15 points at QP step 5 for every codec (falsified below 5) | -1.0 (-5.4 to 3.4), -2.0 (-6.3 to 2.3) and -0.2 (-4.6 to 4.2) | falsified |
| P2c | 4:2:0 round trip alone: drop below 5 points (falsified at 10 or more) | -0.4 (-4.8 to 4.0) | supported |

What this shows, for this policy and suite:

- **No setting tested hurts the policy.** All 18 coded conditions lie within
  2.5 points of the untouched rate, and every interval contains zero. The
  harshest settings deliver about 0.01 bits per pixel and 28 to 30 dB. At those
  settings the frames are visibly broken (below: source on the left, HEVC
  QP 46 as delivered on the right; top row agent view, bottom row wrist
  camera), yet the policy succeeds as often as with clean frames.
- **The prediction I was most confident of failed.** P2b predicted a drop of at
  least 15 points at the harshest QP, based on P1. LIBERO shows none, so a
  QP that ruins one policy can leave another untouched. Which settings are
  safe is a property of the policy and the task, not of the codec, and has to
  be measured for each.
- **Consequence for a deployment:** for this policy, AV1 at QP 224 cuts the
  camera traffic to about 0.011 bpp (about 1.5 kbit per 360 px frame, or about
  30 kbit/s per camera at 20 fps) at no measured cost in success.
- **Coding costs more at 360 px but is still small.** Per frame, encode took
  0.36 to 0.44 ms and decode with conversion to RGB took 2.1 to 2.2 ms. A coded
  condition took 35.6 to 38.7 min, against 35.4 min for the 4:2:0 control and
  30.6 min for the untouched run. Most of that gap is the colour conversion,
  which runs on the CPU in this harness.

![P2: source and delivered frames at HEVC QP 46](results/fig_p2_frames_hevc_qp46.png)

Why the two policies differ is not tested here. Plausible factors are frame
size (96 px against 360 px, so the same QP removes less of what matters),
the policy (a diffusion policy that sees one small view against a
vision-language model that sees two views), and the task (precise pushing
against pick-and-place). Separating them would need, for example, PushT
rendered at 360 px, or LIBERO downscaled to 96 px.

Known problems:

- No baseline from the model card was compared; the untouched rate, 84.8 %,
  is this run's own reference.
- At QP step 4, H.264 and HEVC dip to 82.4 and 82.8 %, a drop of 2.0 to
  2.4 points. Both intervals contain zero, and step 5 is above the reference
  again, so this is read as noise.
- The manifest records commit `fe637ed` and `dirty: True`, because it is
  written when the sweep ends. The sweep started at 01:29 on 2026-12-16 from
  `eee874d`. The commits after that changed only the parsing of control
  conditions and the figure code, not anything the sweep measures.
- One suite (`libero_spatial`), one policy, one GPU.

## Licence

MIT. NVIDIA SDK headers and sources are not part of this repository.
