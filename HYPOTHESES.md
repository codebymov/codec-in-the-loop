# Hypotheses

Written before any run. Each hypothesis has a prediction, a falsification
criterion and the experiment that tests it. Thresholds are priors, not results.
Change them only by a dated commit made before the first run of that experiment.

Status values: `open`, `supported`, `falsified`, `inconclusive`.

## Conventions

- **Content:** rollouts on the 74 hand-designed Kinetix levels, rendered at
  256, 512 and 1024 px.
- **Rate unit:** bits per pixel (bpp), so resolutions are comparable.
  `bitrate = bpp * width * height * fps`.
- **Uncertainty:** 95 % bootstrap confidence intervals over clips
  (1000 resamples). "Differs" means the intervals do not overlap.
- **Floor:** every physics metric is reported relative to the same estimator
  on uncompressed frames.
- **Confirmatory vs exploratory:** H0 to H5 are confirmatory. X1 and X2 are
  exploratory and can't be reported as confirmed.
- **Constant-QP condition (registered 2026-12-11, after the VBR results of
  E1 and E2 were seen, before any constant-QP run):** with VBR the encoder
  spent at most about 0.1 bpp at 256 px and 0.03 bpp at 1024 px whatever the
  target, so most rate-distortion curves had too few distinct points. H2, H3,
  H4 and H5 are therefore also evaluated on `grid_v01_qp`
  (`rate_control: constqp`, six QP steps per codec), with unchanged
  thresholds, and reported separately from the VBR grid. Because the VBR
  results were known when this was registered, it is not a blind test.
  On this grid the rate axis of H5 is the QP step, and "equal bpp" in H4
  means both chroma formats linearly interpolated (in log bpp) to the same
  measured bpp, without extrapolation.

## H0: hardware decode pays off only above a frame-size threshold (E0)

- **Prediction:** at 1024 px with 4 or more streams, NVDEC to GPU tensor
  delivers at least 3x the frames per second of software decode to GPU tensor.
  At 256 px with 1 stream the ratio is below 1.5x.
- **Falsified if:** the 1024 px ratio is below 2x, or the 256 px
  single-stream ratio is above 2.5x.
- **Why it matters:** physics-simulation frames are small; the usual advice
  to move decode to the GPU may not hold for them.

## H1: host-to-device copies dominate the hybrid path (E0)

- **Prediction:** on the path "NVDEC, download to host, upload again", copies
  take at least 30 % of per-frame wall time at 1024 px.
- **Falsified if:** the copy share is below 15 %.
- **Why it matters:** this is the share a unified-memory SoC could remove
  (see X1).

## H2: AV1 beats HEVC on flat synthetic content, and B-frames help (E1)

- **Prediction:** at preset P4, AV1 reaches a BD-rate of -10 % or better
  against HEVC (PSNR-Y). B-frames give -15 % or better against IPPP for the
  same codec.
- **Falsified if:** AV1 against HEVC is worse than -3 %, or B-frames against
  IPPP are worse than -5 %.

## H3: VMAF does not track physical fidelity on this content (E1 + E2)

- **Prediction:** across the E1 grid, Spearman correlation between VMAF and
  position error is weaker (smaller in magnitude) than between PSNR-Y and
  position error. At least 5 % of grid cells at 256 px have VMAF >= 80 while
  colour-class error exceeds 1 % or mean contact-timing error exceeds 1 frame.
- **Falsified if:** VMAF correlates at least as strongly as PSNR-Y, and fewer
  than 1 % of 256 px cells meet the "VMAF fine, physics broken" condition.
- **Note:** VMAF models were trained on natural video. A null result here is
  still worth reporting.

## H4: chroma subsampling damages colour-coded task semantics at low resolution (E2)

- **Prediction:** at 256 px and equal bpp, 4:2:0 has a higher colour-class
  error than 4:4:4. At 1024 px the two do not differ.
- **Falsified if:** 4:2:0 and 4:4:4 do not differ at 256 px.
- **Why it matters:** in Kinetix the role of an object (goal, target, hazard)
  is encoded only in its colour.

## H5: velocity degrades before position (E2)

- **Prediction:** as bpp falls, relative velocity error crosses 2x its floor
  at a bpp at least one grid step higher than relative position error does.
- **Falsified if:** both cross 2x at the same grid step, or position crosses
  first.
- **Why it matters:** velocity is a finite difference of position, so
  frame-to-frame codec noise is amplified. Dynamics models need velocity.

## Exploratory

### X1: platform portability (E0, `platform` axis)

Same harness on x86 with a discrete GPU, on ARM64 CPU only, and on an ARM SoC
with unified memory if one is available. Report frames per second, copy share
and frames per joule. No prediction is registered because SoC hardware access
is not confirmed.

### X2: NEON against AVX2 for the software colour-conversion kernel (E0)

Report throughput per core for the NV12 to RGB kernel in `native/`.
No threshold registered.

### X3: is the PushT loss at mild settings chroma subsampling? (registered 2026-12-16)

Exploratory, registered after the P1 results were seen, so it can't confirm
anything. P1 found that a 4:2:0 round trip without a codec cost 8.4 points
(2.2 to 14.6) and that QP step 0 of every codec was level with it. Six more
conditions of 500 episodes (`configs/experiments/x3_policy_pusht_chroma.yaml`):
a repeat of the untouched reference and of the 4:2:0 control, a 4:4:4 round
trip (colour conversion without subsampling), and HEVC 4:4:4 at QP 16, 22 and
28 against P1's HEVC 4:2:0 at the same QP. What would point to subsampling:
the 4:4:4 conditions level with the reference while the 4:2:0 repeat drops
again. Reported as measured, with the two references side by side.

## R2: random-access decode for training (registered 2026-12-12)

Registered before any timing run of `configs/experiments/r2_random_access.yaml`.
Known at registration, from a seek-accuracy check on four clips at 256 px: both
backends return the right frame for all three codecs when FFmpeg's NVENC wrapper
writes the MP4; the mean number of frames decoded before a random target (3.6,
26.6 and 93 for intervals 8, 60 and 250 in a 1024-frame file); and stored rates
at intervals 8, 60 and 250. No throughput or latency had been measured. R2a to
R2d are confirmatory for this content and machine only.

### R2a: long keyframe intervals make single-frame sampling slow

- **Prediction:** for single random frames at 1024 px, samples per second at
  keyframe interval 250 are at most 25 % of those at interval 8, for both
  backends and all codecs (IPPP).
- **Falsified if:** the ratio is above 50 % for either backend.

### R2b: clips pay a smaller penalty than single frames

- **Prediction:** for random 16-frame clips, the slowdown from interval 8 to
  interval 250 is less than half the slowdown for single frames (same codec,
  backend, resolution).
- **Falsified if:** the clip slowdown is as large as the single-frame slowdown
  or larger.

### R2c: hardware seek pays off only at large frames

- **Prediction:** for single random frames at interval 60 (IPPP), hardware seek
  delivers at least 2x the samples per second of software seek at 1024 px, and
  less than 1.5x at 256 px.
- **Falsified if:** the 1024 px ratio is below 1.2x, or the 256 px ratio is
  above 2.5x.

### R2d: intra-only storage is expensive on this content

- **Prediction:** at fixed QP, keyframe interval 1 stores at least 3x the bits
  of interval 60 (IPPP), for all codecs and both resolutions.
- **Falsified if:** the ratio is below 2x for any codec.

## P1: a hardware codec in front of a frozen policy, stage A (registered 2026-12-15)

Registered before the first full run of `configs/experiments/p1_policy_pusht.yaml`.
The policy is the public `lerobot/diffusion_pusht` checkpoint; every camera frame
it receives has been through NVENC and a decoder (one stream per environment, a
keyframe at reset, then P-frames, constant QP). The predictions restate what
`docs/PLAN.md` expected on 2026-12-12: success stays flat until the settings
are harsh.

Known at registration:

- the uncoded baseline with stock `lerobot-eval`, 500 episodes at batch size 20:
  294 successes, 58.8 % (95 % Wilson interval 54.4 to 63.0 %); the model card
  reports 65.4 %;
- three 8-episode checks of the harness: 3 of 8 with HEVC at QP 28, 3 of 8 with
  H.264 at QP 34, 7 of 8 with frames untouched. Too few episodes to conclude
  anything, but they were seen;
- two stock runs with the same seeds do not give the same episodes (GPU
  arithmetic is not reproducible run to run here), so conditions are compared
  as independent samples, not episode by episode;
- on 61 frames of a random rollout: the 4:2:0 round trip without a codec gives
  40.0 dB RGB PSNR, QP 16 gives 39.4 dB, QP 40 gives about 32 dB.

Conventions for P1: the reference is the `none` condition of the same run
(frames untouched, same batch size and seeds). "Drop" is reference success rate
minus condition success rate in percentage points. With 500 episodes a side, a
drop has a standard error of about 3.1 points, so the thresholds below are
coarse on purpose. P1a to P1c are confirmatory for this policy, task and machine
only.

### P1a: no loss at moderate QP

- **Prediction:** at QP steps 0 to 2 (QP 16, 22, 28 for H.264 and HEVC; 64, 96,
  128 for AV1) the drop, pooled over the three codecs at each step, is below
  5 points.
- **Falsified if:** the pooled drop is 10 points or more at any of these steps.

### P1b: the highest QP breaks the policy

- **Prediction:** at QP step 5 (QP 46; 224 for AV1) the drop is at least
  15 points for every codec.
- **Falsified if:** the drop is below 5 points for any codec.

### P1c: chroma subsampling alone is harmless

- **Prediction:** the 4:2:0 round trip without a codec has a drop below
  5 points.
- **Falsified if:** its drop is 10 points or more.
- **Why it matters:** at 96 px the colour conversion alone already costs more
  PSNR than a codec at QP 16 adds, so it has to be separated from the codec.

## P2: a hardware codec in front of a frozen policy, stage B (registered 2026-12-15)

Registered before the first full run of `configs/experiments/p2_policy_libero.yaml`
and before any P1 condition had finished. Same harness as P1; the policy is the
public `lerobot/smolvla_libero` checkpoint on the ten `libero_spatial` tasks,
50 episodes each, with both 360 px cameras coded as separate streams. The
conventions of P1 apply (reference `none`, drop in percentage points, conditions
compared as independent samples). P2a to P2c are confirmatory for this policy,
suite and machine only.

Known at registration: a 1-episode smoke test succeeded; 4 of 4 episodes of
task 0 succeeded with frames untouched; 7 of 8 episodes of tasks 0 and 1
succeeded with HEVC at QP 28, at about 40 dB (agent view) and 36 to 37 dB
(wrist camera) RGB PSNR. No baseline success rate has been measured.

### P2a: no loss at moderate QP

- **Prediction:** at QP steps 0 to 2 the drop, pooled over the three codecs at
  each step, is below 5 points.
- **Falsified if:** the pooled drop is 10 points or more at any of these steps.

### P2b: the highest QP breaks the policy

- **Prediction:** at QP step 5 (QP 46; 224 for AV1) the drop is at least
  15 points for every codec.
- **Falsified if:** the drop is below 5 points for any codec.

### P2c: chroma subsampling alone is harmless

- **Prediction:** the 4:2:0 round trip without a codec has a drop below
  5 points.
- **Falsified if:** its drop is 10 points or more.

## P3: LIBERO with a 96 px camera: is it frame size? (registered 2026-12-17)

Registered before the full run of `configs/experiments/p3_policy_libero_96.yaml`.
P1 and P2 differ in frame size, policy and task at once. P3 keeps P2's policy,
suite, seeds and harness, and changes only the frame size the codec sees: both
cameras are box-filtered from 360 to 96 px, go through the condition at 96 px
(padded to 160 for NVENC, as in P1), and are scaled back to 360 px (bilinear)
for the policy. HEVC 4:2:0 only, at the six QPs of P1 and P2. The reference for
P3a to P3c is the 96 px condition without a codec (`none_r96`), so the drop is
what the codec adds on top of the smaller camera. The 360 px untouched condition
is repeated alongside, without a prediction. Conventions as in P1.

Known at registration, from a pilot of 8 episodes per task (80 per condition,
`cache/tiny/results/p3_policy_libero_96.csv`): `none_r96` 68 of 80 (85.0 %,
27.4 dB against the 360 px source); HEVC QP 34 at 96 px 53 of 80 (66.2 %).
These pilot episodes are not part of the results.

### P3a: at PushT's frame size the codec does harm SmolVLA

- **Prediction:** the drop against `none_r96` is at least 10 points at QP 34
  and at least 20 points at QP 46.
- **Falsified if:** the drop at QP 46 is below 5 points.
- **Why it matters:** if the harm returns at 96 px, frame size, not the policy,
  is the main reason LIBERO was robust in P2.

### P3b: the mildest QPs stay harmless at 96 px

- **Prediction:** at QP 16 and QP 22 the drop against `none_r96` is below
  5 points.
- **Falsified if:** it is 10 points or more at either.

### P3c: chroma subsampling alone stays harmless at 96 px

- **Prediction:** the 4:2:0 round trip at 96 px has a drop below 5 points
  against `none_r96`.
- **Falsified if:** its drop is 10 points or more.
- **Why it matters:** PushT lost 7.2 points to 4:2:0 at 96 px; if SmolVLA does
  not, the chroma effect belongs to the policy, not to the frame size.

## P4: realistic transport in front of the PushT policy (registered 2026-12-17)

Registered before any run of `configs/experiments/p4_policy_pusht_transport.yaml`;
the stream code was checked on synthetic frames only. P1 to P3 isolate the codec
at constant QP. A robot that streams its camera also meets latency, a rate
controller and lost packets. Same policy, seeds and HEVC 4:2:0 settings as P1;
conventions as in P1, with the untouched condition of this sweep as reference
unless stated. The policy runs 8 actions per inference on its last
2 observations, at 10 fps.

### P4a: latency matters only from a few hundred milliseconds

- **Prediction:** frames delivered 1 step late (100 ms) cost less than 5
  points; 4 steps late (400 ms) cost at least 10 points.
- **Falsified if:** 4 steps late costs less than 3 points.

### P4b: low-delay CBR costs success against constant QP at the same rate

- **Prediction:** CBR with a one-frame buffer at 9.3, 6.6 and 4.9 kbit/s per
  camera (P1's mean HEVC rates at QP 22, 28 and 34) succeeds at least 5 points
  less than P1's constant-QP condition at that QP, at each rate. This compares
  across sweeps (P1 and P4), whose untouched references may differ by a few
  points; the difference of the two references is reported with it.
- **Falsified if:** CBR does as well or better than constant QP at all three
  rates.

### P4c: lost packets cost more than the codec

- **Prediction:** with a keyframe every 10 frames at QP 22, dropping 5 % of the
  P-frame packets costs at least 10 points against the same stream without
  loss; dropping 1 % costs less than 5 points.
- **Falsified if:** 5 % loss costs less than 3 points.

## T1: fine-tuning the PushT policy on coded frames (registered 2026-12-17)

Registered before any training or evaluation of T1; only a 2-step CPU smoke
test of the training command and a build of the dataset without the encoder
were run. Configs: `configs/experiments/t1_finetune_pusht.yaml` (datasets and
training) and `t1_eval_clean.yaml` / `t1_eval_coded.yaml` (evaluation).

Is the PushT policy's sensitivity to the codec (P1) fixed by a setting or by
data? Two fine-tunes of `lerobot/diffusion_pusht` on `lerobot/pusht_image`
(206 demonstrations), identical apart from the images: **clean** (frames as
recorded; the control for the effect of fine-tuning itself) and **coded**
(each demonstration passed through one of five levels as a stream, 41 or 42
each: untouched, 4:2:0 round trip, HEVC 4:2:0 at QP 22, 34 and 46, coded
exactly as the evaluation harness codes a camera). LeRobot's stock training
recipe (Adam, lr 1e-4, 500 warm-up steps, cosine decay), batch 64, 20,000
steps, seed 1000, the same for both. If training takes more than 1.5 h per
arm, the step count is reduced for both arms before any evaluation, and the
change is recorded here. Each policy is evaluated as in P1 (500 episodes,
seeds 1000 to 1499): untouched, 4:2:0 round trip, and HEVC 4:2:0 at QP 28,
34 and 40. QP 34 is in the coded training data; QP 28 and 40 are not. A drop
is against the same policy's untouched run.

### T1a: training on coded frames removes most of the harm

- **Prediction:** averaged over QP 28, 34 and 40, the coded policy's drop is
  at least 10 points smaller than the clean policy's.
- **Falsified if:** it is less than 3 points smaller.

### T1b: it carries over to QPs not seen in training

- **Prediction:** at QP 28 and at QP 40 separately, the coded policy's drop is
  at least 5 points smaller than the clean policy's.
- **Falsified if:** it is not smaller at either.

### T1c: the chroma loss goes away

- **Prediction:** the coded policy's drop from the 4:2:0 round trip alone is
  below 3 points.
- **Falsified if:** it is 7 points or more.

### T1d: robustness costs nothing on clean frames

- **Prediction:** the coded policy's untouched success is no more than
  5 points below the clean policy's.
- **Falsified if:** it is 10 points or more below.

## B1: breadth across LIBERO suites (registered 2026-12-17)

Registered before any run of `configs/experiments/b1_libero_{object,goal,10}.yaml`;
the three suites were only built and reset once, without a policy. P2 and P3
used one suite, `libero_spatial`. B1 repeats their two key settings on the
other three suites the same checkpoint was trained on: `libero_object`,
`libero_goal` and `libero_10` (long-horizon, up to 520 steps). Same policy,
harness and seeds; 32 episodes per task (320 per condition), so intervals are
wider than in P2 and P3 (about ±6 points on a drop). Four conditions per
suite: untouched at 360 px, untouched at 96 px, HEVC QP 46 at 360 px, and
HEVC QP 34 at 96 px (padded to 160 px, as P3).

### B1a: the harshest QP stays harmless at 360 px on every suite

- **Prediction:** in each suite, HEVC QP 46 at 360 px costs less than 5
  points against the untouched 360 px run.
- **Falsified if:** it costs 10 points or more in any suite.

### B1b: at 96 px a moderate QP harms every suite

- **Prediction:** in each suite, HEVC QP 34 at 96 px costs at least 10 points
  against the untouched 96 px run.
- **Falsified if:** it costs less than 5 points in every suite.

### B1c: the smaller camera alone stays harmless on every suite

- **Prediction:** in each suite, the untouched 96 px run is within 5 points of
  the untouched 360 px run.
- **Falsified if:** it is 10 points or more below in any suite.

## N1: an Nsight Systems trace of the decode paths (registered 2026-12-18)

E0 measured the copies of the round-trip path with a wall-clock timer (H1);
N1 looks at the same paths with Nsight Systems (CUDA, NVTX and NVDEC API
tracing; CPU sampling is not available without root) and tries the usual fix,
pinned host and device buffers allocated once
(`scripts/trace_decode.{py,sh}`, `scripts/trace_report.py`). One HEVC stream,
one process, 320 frames of which the first 64 are dropped, at 256 and
1024 px; four paths: NVDEC zero copy, NVDEC round trip through pageable host
memory (as E0), the same round trip with pinned buffers, and software decode
then upload. Registered before the full run. Disclosed: a 60-frame smoke test
at 256 px, run while another experiment used the GPU, to check the tooling;
there the pinned round trip took about half the time per frame of the
pageable one. It is not reported as a result.

### N1a: the copies dominate the round trip at 1024 px

- **Prediction:** on the pageable round trip at 1024 px, the two copy ranges
  take at least 50 % of the wall time per frame.
- **Falsified if:** they take less than 30 %.

### N1b: pinned buffers remove most of the copy cost

- **Prediction:** at 1024 px, pinned buffers cut the time of the two copies
  per frame by at least half against the pageable round trip.
- **Falsified if:** they cut it by less than 20 %.

### N1c: with pinned buffers the round trip comes close to zero copy

- **Prediction:** at 1024 px, the pinned round trip reaches at least 60 % of
  the zero-copy path's frames per second.
- **Falsified if:** it reaches less than 40 %.

## K1: a fused CUDA kernel from NV12 to a model-ready tensor (registered 2026-12-18)

A training loader that reads video usually takes NVDEC's RGB output and then
transposes it to CHW, casts it to float, divides by 255 and normalises it, one
CuPy or PyTorch operation at a time. K1 replaces all of that, and NVDEC's own
colour conversion, with one CUDA kernel that reads the decoder's NV12 surface
and writes the normalised float32 CHW tensor (`native/cuda/nv12_to_tensor.cu`,
compiled with NVRTC; `cil/cuda_kernels.py`). Its 8-bit output is tested
bit-exact against the CPU scalar and AVX2 kernels (`tests/test_cuda_kernels.py`).
Measured with N1's harness: one HEVC stream, one process, 320 frames of which
the first 64 are dropped, at 256 and 1024 px, paths `nvdec_rgb_prep` (NVDEC
RGB, then the CuPy steps) and `nvdec_nv12_fused`. Registered before any timing
run; the only runs so far were 40-frame checks that the paths execute, whose
times were not looked at.

### K1a: one kernel does the GPU work of several

- **Prediction:** at 1024 px, the fused kernel's GPU time per frame is at most
  a third of the GPU kernel time per frame of the reference path (NVDEC's
  colour conversion plus the CuPy steps), from CUDA's own kernel records.
- **Falsified if:** it is more than two thirds.

### K1b: and that shows end to end

- **Prediction:** at 1024 px, decode to a normalised float32 tensor runs at
  least 1.25 times as many frames per second with the fused kernel as with the
  reference path.
- **Falsified if:** less than 1.05 times.

## N2: several decode streams, in one process or in many (registered 2026-12-18)

E0 decoded several streams with one process, and so one CUDA context, per
stream, and saw the summed throughput at 1024 px stay near that of one stream
(N1's single stream is faster than E0's four together). N2 asks why, and
whether one process with a thread per stream does better
(`scripts/trace_streams.{py,sh}`): HEVC at 1024 px, NVDEC to NV12 in device
memory (no colour conversion), 1, 2, 4 and 8 streams, as threads in one
process and as separate processes, 6,000 frames per stream after 64 warm-up
frames, three repeats each; `nvidia-smi` samples the decoder's utilisation
every 100 ms. Not blind: the E0 and N1 numbers above were known. Disclosed: a
smoke test with 2 streams and 200 frames each gave about 4,100 frames per
second as threads and 4,400 as processes; it is not a result.

### N2a: one stream already fills the decoder

- **Prediction:** the aggregate frames per second with 2, 4 or 8 streams, in
  the better mode, are at most 1.3 times those of one stream, and one stream
  keeps the decoder at least 80 % busy.
- **Falsified if:** any count reaches 1.6 times one stream, or one stream
  keeps the decoder less than 50 % busy.

### N2b: threads in one process keep up with separate processes

- **Prediction:** at 4 and 8 streams, threads in one process reach at least
  95 % of the aggregate frames per second of separate processes.
- **Falsified if:** they reach less than 80 % at either count.

### N2c: many contexts cost throughput

- **Prediction:** 8 separate processes reach at most 90 % of one stream's
  frames per second.
- **Falsified if:** they reach 100 % or more.

## R1: a coding loop that stays on the GPU (registered 2026-12-18)

Every policy experiment coded frames with `cil.policy.stream.FrameStream`:
colour conversion in NumPy on the CPU, and host frames passed to NVENC and
from NVDEC through PyAV. R1 moves the whole loop onto the GPU
(`cil/policy/gpu_stream.py`): two new CUDA kernels for RGB to NV12 and NV12 to
RGB (`native/cuda/stream_colour.cu`, bit-exact with the NumPy reference),
PyNvVideoCodec's encoder with device input and its decoder, one packet per
frame and zero delay. `scripts/bench_stream.py` codes the same 400 frames
(LIBERO's scene camera from B1, resized; 38 more for warm-up) at HEVC QP 34,
4:2:0, P4, at 160, 360 and 1024 px, three ways: `host` (FrameStream),
`gpu_from_host` (the GPU loop with an upload before and a download after, a
drop-in replacement) and `gpu_resident` (frames already on the GPU, as from
Kinetix). Registered before any run on real frames. Disclosed: while getting
zero delay to work, a probe on synthetic 360 px frames printed the GPU
encoder's call times (0.3 to 0.6 ms); the host path was not timed.

### R1a: the GPU loop is much faster as a drop-in

- **Prediction:** at 360 px, `gpu_from_host` takes at most a third of the
  median time per frame of `host`.
- **Falsified if:** it takes more than two thirds.

### R1b: at large frames, staying on the GPU matters

- **Prediction:** at 1024 px, `gpu_resident` is at least 1.5 times as fast
  per frame as `gpu_from_host`.
- **Falsified if:** less than 1.1 times.

### R1c: and it codes the same

- **Prediction:** at every size, the GPU loop's PSNR is within 0.3 dB of the
  host loop's and its bytes per frame within 10 %.
- **Falsified if:** any size differs by more than 1.0 dB or 25 %.

## S1: the headline results with new episode seeds (registered 2026-12-18)

Every policy condition so far ran once, on episode seeds from 1000. S1 runs
the four headline LIBERO settings (`libero_spatial`: untouched and HEVC QP 46
at 360 px, untouched and HEVC QP 34 at 96 px) and the PushT headline
(untouched and HEVC QP 34) twice more, with seeds from 2000 and from 3000;
500 episodes per condition, everything else as P1 to P3
(`configs/experiments/s1_*.yaml`). The originals are P2 and P3 (LIBERO: 85.0,
86.8, 86.6 and 67.6 %) and P1 (PushT: 58.6 and 26.8 %).

### S1a: QP 46 at 360 px stays harmless

- **Prediction:** in each new seed set, LIBERO HEVC QP 46 at 360 px costs less
  than 5 points against untouched 360 px.
- **Falsified if:** it costs 10 or more in either.

### S1b: QP 34 at 96 px stays harmful

- **Prediction:** in each new seed set, LIBERO HEVC QP 34 at 96 px costs at
  least 10 points against untouched 96 px.
- **Falsified if:** it costs less than 5 in either.

### S1c: PushT at QP 34 stays broken

- **Prediction:** in each new seed set, PushT HEVC QP 34 costs at least 20
  points against untouched.
- **Falsified if:** it costs less than 10 in either.

### S1d: seeds move success by no more than sampling noise

- **Prediction:** for every condition, success across the three seed sets
  (original and two new) spans at most 8 points.
- **Falsified if:** any condition spans more than 15.

## Results log

Statuses were set on 2026-12-16 from the numbers in `docs/RESULTS.md`. A prediction
counts as supported only when every part of it holds; when a part fails without
meeting the falsification criterion, the status is inconclusive. The commit is
the code the result was measured with.

| ID | Status | Date | Commit | Note |
|----|--------|------|--------|------|
| H0 | inconclusive | 2026-12-16 | 3dec51e | 1024 px, 4 and 12 streams: 5.0-6.6x (predicted >= 3x). 256 px, 1 stream: 1.46x H.264, 1.11x HEVC, 1.60x AV1 (predicted < 1.5x; AV1 just above, far from the 2.5x that falsifies) |
| H1 | supported | 2026-12-16 | 3dec51e | copies take 90-93 % of round-trip time at 1024 px by the timer, 65-83 % by the throughput estimate (predicted >= 30 %); one CUDA context per stream |
| H2 | falsified | 2026-12-16 | 12d044c, a34f0c6 | B-frames never reach -15 % and are worse than -5 % in 6 of 10 VBR and all 10 constant-QP conditions. AV1 vs HEVC: -23 to -26 % on the constant-QP grid, but -1.8 % (IPPP, 1024 px) on the VBR grid |
| H3 | inconclusive | 2026-12-16 | 12d044c, a34f0c6 | VMAF tracks position error more strongly than PSNR-Y, not less (VBR -0.165 vs -0.063; QP -0.102 vs -0.065), but 29 and 36 of 60 cells at 256 px are "VMAF >= 80, physics broken"; half of those rest on the contact-timing metric |
| H4 | inconclusive | 2026-12-16 | 12d044c, a34f0c6 | VBR: 4:2:0 worse at 256 px at 5 of 6 rates, as predicted, but also (by 0.04 points) at 1024 px. Constant QP at equal bpp: differ at 256 px only from 0.05 bpp up |
| H5 | inconclusive | 2026-12-16 | 12d044c, a34f0c6 | VBR: neither metric reaches 2x its floor. Constant QP: 3 of 20 configurations cross, velocity first once, same step once, position first once |
| R2a | supported | 2026-12-16 | c69aabd | 6-21 % in all 12 combinations (predicted <= 25 %) |
| R2b | supported | 2026-12-16 | c69aabd | clip slowdown 0.27-0.39 of the single-frame slowdown (predicted < 0.5) |
| R2c | inconclusive | 2026-12-16 | c69aabd | met at 256 px (0.59-1.24x) and for H.264 at 1024 px (2.19x); HEVC 1.77x and AV1 1.93x fall between 1.2x and 2x |
| R2d | supported | 2026-12-16 | c69aabd | 5.8-9.0x (predicted >= 3x) |
| P1a | falsified | 2026-12-16 | 2451aae | pooled drops 5.3, 8.3, 16.7 points at QP steps 0-2 |
| P1b | supported | 2026-12-16 | 2451aae | drops 53.8-56.8 points at step 5 |
| P1c | inconclusive | 2026-12-16 | 2451aae | drop 8.4 points (2.2 to 14.6) |
| P2a | supported | 2026-12-16 | 3a13f59 | pooled drops -1.1, -0.8, 0.5 points at QP steps 0-2 |
| P2b | falsified | 2026-12-16 | 3a13f59 | drops -1.0 (H.264), -2.0 (HEVC), -0.2 (AV1) at step 5, all below 5; success 85-87 % at 28-30 dB |
| P2c | supported | 2026-12-16 | 3a13f59 | drop -0.4 points (-4.8 to 4.0) |
| P3a | supported | 2026-12-17 | 782a95a | drops 19.0 (13.9 to 24.1) at QP 34 and 78.0 (74.1 to 81.9) at QP 46 |
| P3b | supported | 2026-12-17 | 782a95a | drops -0.2 (QP 16) and 2.0 (QP 22) |
| P3c | supported | 2026-12-17 | 782a95a | drop -1.6 points (-5.7 to 2.5) |
| P4a | supported | 2026-12-17 | 782a95a | drops 1.6 (100 ms) and 10.2 (4.1 to 16.3; 400 ms) |
| P4b | inconclusive | 2026-12-17 | 782a95a | CBR 47.0 / 48.8 / 45.4 % against P1 QP 22/28/34 at 49.0 / 42.2 / 26.8 %; not 5 points below at any rate, 2.0 below at 9.3 kbit/s; CBR overshot its targets by 11-30 % |
| P4c | falsified | 2026-12-17 | 782a95a | 5 % loss costs 0.4 points (-5.8 to 6.6), 1 % costs -0.8 |
| T1a | inconclusive | 2026-12-18 | 93b462b | mean drop over QP 28/34/40: 34.7 (clean) vs 29.7 (coded); gain 5.0 (-1.8 to 11.8), predicted >= 10 |
| T1b | inconclusive | 2026-12-18 | 93b462b | gain -1.2 (-9.7 to 7.3) at QP 28 and 7.8 (0.1 to 15.5) at QP 40; 8.4 at QP 34 (in training) |
| T1c | falsified | 2026-12-18 | 93b462b | coded policy loses 9.0 points (2.9 to 15.1) to 4:2:0; clean fine-tune 15.6 |
| T1d | supported | 2026-12-18 | 93b462b | coded policy 62.4 % untouched vs 61.0 % clean |
| B1a | falsified | 2026-12-18 | e0772fa | QP 46 at 360 px: object -2.2, goal 1.9, 10 15.0 points |
| B1b | inconclusive | 2026-12-18 | e0772fa | QP 34 at 96 px: object 29.4, goal 0.0, 10 25.9 points |
| B1c | supported | 2026-12-18 | e0772fa | 96 px untouched vs 360 px: object 4.4, goal 2.2, 10 4.1 points |
| N1a | supported | 2026-12-18 | ae6fb2a | copies 89 % of the pageable round trip at 1024 px |
| N1b | supported | 2026-12-18 | ae6fb2a | pinned buffers cut the copy time by 72 % |
| N1c | supported | 2026-12-18 | ae6fb2a | pinned round trip 62 % of zero-copy frames per second |
| K1a | supported | 2026-12-18 | 648d3b9 | fused 0.014 ms GPU per frame against 0.129 ms (11 %) at 1024 px |
| K1b | supported | 2026-12-18 | 648d3b9 | 1.69 times the frames per second at 1024 px (4,783 against 2,830) |
| N2a | falsified | 2026-12-18 | 648d3b9 | throughput 0.92 times one stream (held); one-stream utilisation read 37 to 41 % (below 50 %), a reading too short to trust; 95 to 100 % in an exploratory 7 s run |
| N2b | supported | 2026-12-18 | 648d3b9 | threads 99 % and 100 % of processes at 4 and 8 streams |
| N2c | inconclusive | 2026-12-18 | 648d3b9 | 8 processes 92 % of one stream; threads lose the same |
| R1a | supported | 2026-12-18 | 671c119 | drop-in GPU loop 0.56 ms against 2.93 ms per frame at 360 px (19 %) |
| R1b | supported | 2026-12-18 | 671c119 | frames on the GPU 1.71 times faster than the drop-in at 1024 px |
| R1c | falsified | 2026-12-18 | 671c119 | bytes within 0.4 %, PSNR 1.9 to 2.0 dB lower: FFmpeg codes the keyframe at 0.8 x QP; with i_qfactor=1 the host loop matches (exploratory) |
| S1a | supported | 2026-12-18 | 671c119 | QP 46 at 360 px cost 0.6 and 0.8 points |
| S1b | supported | 2026-12-18 | 671c119 | QP 34 at 96 px cost 13.2 and 15.6 points |
| S1c | supported | 2026-12-18 | 671c119 | PushT QP 34 cost 37.0 and 37.6 points |
| S1d | supported | 2026-12-18 | 671c119 | largest span 5.8 points (PushT untouched, 58.6 to 64.4 %) |
| X3 | exploratory (no status) | 2026-12-16 | 310f8c8 | the pattern that would point to subsampling appeared: 4:2:0 repeat 50.4 % (P1 50.2 %), 4:4:4 round trip 61.0 %, HEVC 4:4:4 6.4-8.6 points above HEVC 4:2:0 at QP 16-28; untouched repeat 56.4 % (P1 58.6 %) |
