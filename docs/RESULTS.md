# Detailed results

The front page (`README.md`) summarises these sections. Every number here is
read from the files in `results/`, and every registered prediction is in
`HYPOTHESES.md` with its status. One machine throughout: RTX 5060 Ti,
driver 580.196.07, FFmpeg n8.1.4.

Contents:

- [How the measurement is defined](#how-the-measurement-is-defined)
- [Implementation notes](#implementation-notes)
- [E0: decode-to-tensor throughput](#results-v01-e0-decode-to-tensor-throughput)
- [N1: an Nsight Systems trace of the decode paths](#results-n1-an-nsight-systems-trace-of-the-decode-paths-and-a-fix)
- [K1: a fused CUDA kernel from NV12 to a model-ready tensor](#results-k1-a-fused-cuda-kernel-from-nv12-to-a-model-ready-tensor)
- [N2: several decode streams, in one process or in many](#results-n2-several-decode-streams-in-one-process-or-in-many)
- [R1: a coding loop that stays on the GPU](#results-r1-a-coding-loop-that-stays-on-the-gpu)
- [E1 and E2 on the VBR grid](#results-v01-e1-and-e2-on-grid_v01)
- [E1 and E2 on the constant-QP grid](#results-constant-qp-grid-e1-and-e2)
- [R2: random-access decode for training](#results-r2-random-access-decode-for-training)
- [P1 and X3: a codec in front of the PushT policy](#results-p1-a-hardware-codec-in-front-of-a-robot-policy-pusht)
- [P2: a codec in front of SmolVLA on LIBERO](#results-p2-the-same-codecs-in-front-of-smolvla-libero)
- [P3: SmolVLA on LIBERO with a 96 px camera](#results-p3-smolvla-on-libero-with-a-96-px-camera)
- [P4: latency, CBR and packet loss in front of PushT](#results-p4-latency-cbr-and-packet-loss-in-front-of-pusht)
- [T1: fine-tuning the PushT policy on coded frames](#results-t1-fine-tuning-the-pusht-policy-on-coded-frames)
- [B1: the same settings on three more LIBERO suites](#results-b1-the-same-settings-on-three-more-libero-suites)
- [S1: the headline results on two more seed sets](#results-s1-the-headline-results-on-two-more-seed-sets)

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

## Implementation notes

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
- Encodes through FFmpeg (R2 and every policy experiment) code intra frames at
  0.8 times the stated constant QP, FFmpeg's default `i_qfactor` for NVENC;
  P-frames are at the stated QP. Encodes through PyNvVideoCodec (E1, E2) use
  one QP for every frame. Found in R1.
- E0 runs on `x86_dgpu` only; the ARM platforms and the NEON and CUDA kernels
  are recorded as not run. The Nsight Systems trace is N1.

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
  CUDA kernels and the ARM platforms (X1) were not run; the Nsight Systems
  trace is N1 below.
- The manifest marks the tree as dirty only because the result files were
  written before it; the code is commit `3dec51e`.

## Results (N1: an Nsight Systems trace of the decode paths, and a fix)

E0 found that copying decoded frames through host memory and back takes most
of the time of the round-trip path (H1: 90 to 93 % by the timer, 65 to 83 %
by throughput). E0 timed this from Python. N1 looks at the same paths with
Nsight Systems and tries the standard fix: pinned host and device buffers,
allocated once and reused for every frame. Predictions N1a to N1c were
registered before the full run (`HYPOTHESES.md`, commit `ae6fb2a`); a
60-frame smoke test at 256 px is disclosed there.

Setup (`scripts/trace_decode.py`, `scripts/trace_decode.sh`,
`scripts/trace_report.py`): one HEVC stream from E0, one process, 320 frames
of which the first 64 are dropped, at 256 and 1024 px. Nsight Systems
2026.5.2 traces CUDA (copies, kernels), NVTX ranges around each stage of
each frame, and the NVDEC API. CPU sampling needs root on this machine
(`perf_event_paranoid` 4) and was not used, so time spent inside a stage is
not broken down further. Four paths:

- **NVDEC, zero copy:** decode to RGB in device memory, wrap as a CuPy tensor
  through DLPack (E0's `nvdec_zero_copy`).
- **NVDEC, round trip via host:** as above, then `cupy.asnumpy` and
  `cupy.asarray`, a new pageable host array and device array per frame (E0's
  `nvdec_roundtrip`, and what a loader that hands frames over on the host
  does).
- **Round trip, pinned buffers:** the same two copies into a pinned host
  buffer and a device buffer allocated once.
- **Software decode, then upload:** FFmpeg's software decoder, the AVX2
  NV12-to-RGB kernel on the CPU, then one upload (E0's `sw_to_gpu`).

The GPU ran no other compute process (the desktop only). 8 traces, about 30 s
in all (`results/e0_trace.csv`; analysis in `results/e0_trace_analysis.json`).
The two 1024 px round-trip traces are in `results/traces/` (0.6 MB each) and
open in the Nsight Systems GUI; the others are not committed.

![N1: time per frame by stage on four decode paths, and a timeline of the round trip](../results/fig_e0_trace.png)

| Size | Path | ms per frame | Frames per second | Decode | Copy D2H | Copy H2D | CPU colour conversion | Other | GPU time in copies |
|---|---|---|---|---|---|---|---|---|---|
| 256 px | NVDEC, zero copy | 0.084 | 11,952 | 0.079 | 0.000 | 0.000 | 0.000 | 0.005 | 0.001 |
| 256 px | NVDEC, round trip via host | 0.158 | 6,339 | 0.059 | 0.037 | 0.055 | 0.000 | 0.007 | 0.022 |
| 256 px | round trip, pinned buffers | 0.087 | 11,443 | 0.048 | 0.018 | 0.016 | 0.000 | 0.005 | 0.017 |
| 256 px | software decode, then upload | 0.101 | 9,915 | 0.020 | 0.000 | 0.056 | 0.022 | 0.003 | 0.016 |
| 1024 px | NVDEC, zero copy | 0.206 | 4,858 | 0.197 | 0.000 | 0.000 | 0.000 | 0.008 | 0.001 |
| 1024 px | NVDEC, round trip via host | 1.017 | 983 | 0.099 | 0.377 | 0.527 | 0.000 | 0.014 | 0.398 |
| 1024 px | round trip, pinned buffers | 0.330 | 3,034 | 0.066 | 0.121 | 0.134 | 0.000 | 0.008 | 0.237 |
| 1024 px | software decode, then upload | 1.410 | 709 | 0.400 | 0.000 | 0.531 | 0.471 | 0.007 | 0.241 |

| | Prediction | Measured | Status |
|---|---|---|---|
| N1a | Copies take at least 50 % of the pageable round trip at 1024 px (falsified below 30 %) | 89 % | supported |
| N1b | Pinned buffers cut the copy time by at least half (falsified below 20 %) | 72 % less | supported |
| N1c | Pinned round trip reaches at least 60 % of zero-copy frames per second (falsified below 40 %) | 62 % | supported |

"Decode" is the time the host spends in the decoder call and in wrapping the
frame (for software decode: waiting for FFmpeg's next frame). "GPU time in
copies" is what the copy engines were busy, from CUDA's own records; the
difference to the copy columns is time the host spends around the copy
(allocating, staging pageable memory, synchronising).

What this shows:

- **The copies cost 89 % of the round trip at 1024 px** (0.90 of 1.02 ms per
  frame), in line with E0's timer estimate (90 to 93 %). The GPU itself
  spends only 0.40 ms per frame on them. The rest is the host's work around a
  pageable copy: a new array per frame, and staging through a driver buffer
  before the DMA can start. The timeline shows it: each host-to-device copy
  occupies the host for about 0.5 ms, and the copy engine for a fraction of
  that at its end.
- **Pinned buffers are the fix.** Allocated once, they cut the copy time by
  72 % (0.90 to 0.26 ms per frame) and bring the round trip from 983 to 3,034
  frames per second: 3.1 times faster, and 62 % of zero copy (4,858). With
  pinned memory nearly all of the copy time is the transfer itself (0.24 ms
  of GPU time for two 3 MB copies, about 26 GB/s), so what remains is the
  PCIe link. A loader that must pass frames through the host should pin and
  reuse its buffers; one that does not need the host should not go there.
- **At 256 px the copies are small** (0.09 ms per frame pageable, 0.03
  pinned), and the pinned round trip (0.087 ms) is as fast as zero copy
  (0.084). Per-call overhead dominates at this size, and software decode
  (0.101 ms) is close behind, as in E0's H0.
- **Software decode at 1024 px** splits evenly: 0.40 ms waiting for FFmpeg,
  0.47 ms in the AVX2 colour conversion and 0.53 ms in the pageable upload.
  The upload is the largest single stage, so pinning would help this path
  too; the decoder alone would still cap it at about 2,500 frames per second.
- **Zero copy is limited by the decoder.** Its decoder call takes 0.20 ms per
  frame at 1024 px against 0.07 ms in the round trips; most likely the
  round trips give NVDEC time to work ahead while the copies run, and zero
  copy waits on it directly. This single stream (4,858 frames per second)
  is above E0's four streams together (4,421), which shared the decoder
  across four CUDA contexts.

Known problems:

- One stream, one process, HEVC only. E0's multi-stream cells are not
  traced; there each stream had its own CUDA context, which Nsight would show
  as time-slicing but which was not captured here.
- No CPU sampling, so time inside the decoder call or inside a pageable copy
  is not split further; the staging explanation above rests on the gap
  between host and GPU copy time, not on a CPU profile.
- NVTX ranges and the synchronisation after each stage add overhead (about a
  microsecond per range, a few per cent at 256 px) and remove overlap between
  stages that a real loader could exploit, so the frames per second here are
  a lower bound for each path.
- The pinned path reuses one buffer, which is only safe when the consumer is
  done with a frame before the next arrives; a real loader needs a small
  ring of buffers.
- N1c holds narrowly (62 % against a threshold of 60 %).

## Results (K1: a fused CUDA kernel from NV12 to a model-ready tensor)

A training loader that reads video usually takes NVDEC's RGB output and then
transposes it to CHW, casts it to float, divides by 255 and normalises it, one
array operation at a time. K1 replaces all of that, and NVDEC's own colour
conversion, with one CUDA kernel: it reads the decoder's NV12 surface and
writes the normalised float32 CHW tensor
([`native/cuda/nv12_to_tensor.cu`](../native/cuda/nv12_to_tensor.cu),
compiled at run time with NVRTC by `cil/cuda_kernels.py`; no `nvcc` needed).
Predictions K1a and K1b were registered before any timing run
(`HYPOTHESES.md`, commit `648d3b9`).

The kernel:

- One thread per 2x2 block of pixels, which shares one U,V pair: two 2-byte Y
  loads and one 2-byte UV load, then four pixels written as `float2` pairs to
  each of the three planes.
- The colour conversion is the one in the C++ CPU kernel (BT.601 limited
  range, replicated chroma, 13-bit fixed point), so its 8-bit output is
  bit-exact with the scalar and AVX2 CPU kernels; `tests/test_cuda_kernels.py`
  checks this on random frames from 16 px to 1024 px, including values outside
  the legal range and a pitched (padded) surface. Normalisation is folded into
  one multiply-add per channel (`x / (255 std) - mean / std`); the float32
  output matches a float64 reference to within 1e-6 of its range, the float16
  variant to within 2e-3.
- Against NVDEC's own RGB output on a real frame, the mean difference is 0.57
  levels and the largest 34, at colour edges: NVDEC interpolates chroma, this
  kernel (like the CPU one) replicates it.

Setup: N1's harness (`scripts/trace_decode.py`), one HEVC stream, one
process, 320 frames of which the first 64 are dropped, at 256 and 1024 px,
traced with Nsight Systems. Two paths that end in the same tensor:

- **NVDEC RGB, then CuPy steps:** `transpose`, `ascontiguousarray`,
  `astype(float32)`, `/ 255`, `- mean`, `/ std` (`prep_reference`).
- **NVDEC NV12, fused CUDA kernel:** the decoder's NV12 output, then
  `nv12_to_tensor(..., "chw_f32")`.

![K1: time per frame from decode to a normalised tensor, and the GPU kernels per frame](../results/fig_k1_kernel.png)

| Size | Path | ms per frame | Frames per second | Decode | To normalised tensor | Other | GPU kernel time | Kernels per frame |
|---|---|---|---|---|---|---|---|---|
| 256 px | NVDEC RGB, then CuPy steps | 0.262 | 3,819 | 0.110 | 0.142 | 0.009 | 0.011 | 7 |
| 256 px | NVDEC NV12, fused CUDA kernel | 0.086 | 11,572 | 0.063 | 0.019 | 0.005 | 0.002 | 2 |
| 1024 px | NVDEC RGB, then CuPy steps | 0.353 | 2,830 | 0.132 | 0.208 | 0.013 | 0.129 | 7 |
| 1024 px | NVDEC NV12, fused CUDA kernel | 0.209 | 4,783 | 0.165 | 0.036 | 0.008 | 0.014 | 2 |

| | Prediction | Measured | Status |
|---|---|---|---|
| K1a | Fused kernel GPU time at most a third of the reference path's at 1024 px (falsified above two thirds) | 0.014 against 0.129 ms (11 %) | supported |
| K1b | Fused path at least 1.25 times the reference's frames per second (falsified below 1.05) | 1.69 times | supported |

"Decode" includes wrapping the frame as a tensor; "GPU kernel time" is from
CUDA's own kernel records and includes PyNvVideoCodec's kernels
(`ConvertNV12BLtoNV12`, which both paths run, and `YuvToRgbKernel`).

What this shows:

- **One kernel does the work of six.** At 1024 px the reference path runs
  seven kernels per frame for 0.129 ms of GPU time; the fused path runs two
  (the decoder's own surface copy and the fused kernel) for 0.014 ms, 11 %.
  The fused kernel alone takes 0.011 ms, against 0.111 ms for the five CuPy
  kernels: each of those reads and writes the whole frame, four of them as
  float32.
- **End to end it is 1.69 times faster, and almost free.** Decode to a
  normalised tensor runs at 4,783 frames per second at 1024 px, against 2,830
  for the reference path, and within 2 % of plain zero-copy decode in N1
  (4,858). At 256 px the gain is 3.0 times (11,572 against 3,819).
- **The reference path loses more on the host than on the GPU.** Its tensor
  steps take 0.208 ms of host time at 1024 px for 0.11 ms of GPU work: each
  CuPy operation is a separate launch and a new allocation. At 256 px, where
  the GPU work is 0.01 ms, it is almost all launch overhead (0.142 ms).

Known problems:

- The kernel times are measured with the frame in the GPU's 32 MB L2 cache
  (a 1024 px float32 frame is 12 MB). The fused kernel moves about 13.5 MB
  per frame in 0.011 ms, more than the 448 GB/s of DRAM could; a loader that
  batches many frames before use would see DRAM-bound times, about 0.03 ms
  per frame for the fused kernel and several times that for the reference.
- One stream, synchronised after each stage, as in N1: no overlap between
  decode and conversion, which a real loader would use.
- The reference is a straightforward CuPy version; a fused CuPy
  `ElementwiseKernel` or `torch.compile` would close part of the gap. The
  comparison is with what a loader typically does, not with the best
  possible array code.
- One NVDEC output format (8-bit 4:2:0); 10-bit (P016) and 4:4:4 surfaces
  are not handled.

## Results (N2: several decode streams, in one process or in many)

E0 decoded several streams with one process, and so one CUDA context, per
stream, and its summed throughput at 1024 px stayed near that of N1's single
stream. N2 asks why, and whether one process with a thread per stream does
better (`scripts/trace_streams.{py,sh}`, `scripts/streams_report.py`): HEVC at
1024 px, NVDEC to NV12 in device memory (no colour conversion), 1, 2, 4 and 8
streams, as threads in one process and as separate processes; 6,000 frames per
stream after 64 warm-up frames, all workers released together by a barrier;
three repeats; `nvidia-smi` samples the decoder's utilisation every 100 ms.
One extra Nsight Systems trace of 4 streams in each mode shows the decode
calls. Predictions N2a to N2c were registered before the runs (commit
`648d3b9`); they were not blind (E0 and N1 were known), and a 2-stream smoke
test is disclosed there. 24 runs and 2 traces
(`results/n2_streams.jsonl`; analysis in `results/n2_streams_analysis.json`).

![N2: aggregate frames per second against stream count, and the decode calls of four streams in each mode](../results/fig_n2_streams.png)

| Streams | Mode | Frames per second, all streams (min to max of 3) | Per stream | Decoder busy |
|---|---|---|---|---|
| 1 | threads, one process | 4,776 (4,770 to 4,827) | 4,776 | 41 % |
| 1 | one process per stream | 4,771 (4,748 to 4,781) | 4,771 | 37 % |
| 2 | threads, one process | 4,375 (4,363 to 4,382) | 2,187 | 79 % |
| 2 | one process per stream | 4,397 (4,377 to 4,402) | 2,198 | 86 % |
| 4 | threads, one process | 4,368 (4,348 to 4,398) | 1,092 | 89 % |
| 4 | one process per stream | 4,397 (4,381 to 4,422) | 1,099 | 89 % |
| 8 | threads, one process | 4,380 (4,350 to 4,383) | 547 | 95 % |
| 8 | one process per stream | 4,397 (4,396 to 4,406) | 550 | 96 % |

| | Prediction | Measured | Status |
|---|---|---|---|
| N2a | More streams give at most 1.3 times one stream, and one stream keeps the decoder at least 80 % busy (falsified at 1.6 times or below 50 %) | 2: 0.92, 4: 0.92, 8: 0.92 times; 37 % busy | falsified |
| N2b | Threads reach at least 95 % of processes at 4 and 8 streams (falsified below 80 %) | 4: 99 %, 8: 100 % | supported |
| N2c | 8 processes reach at most 90 % of one stream (falsified at 100 %) | 92 % | inconclusive |


What this shows:

- **One stream already fills the decoder.** Two, four or eight streams give
  0.92 times the frames per second of one, in either mode: about 4,400 frames
  per second at 1024 px is what NVDEC delivers for HEVC on this GPU, however
  it is fed. The timelines show it: with four streams each `Decode` call takes
  about 1.7 ms, because the four streams wait their turn on the same decoder.
  For a training loader this means more decode threads add nothing once one
  stream keeps NVDEC busy; the time is better spent on the steps after decode
  (K1).
- **N2a is falsified as registered, on the utilisation half.** The throughput
  half held (at most 0.92 times one stream, against at most 1.3), but the
  one-stream runs read 37 to 41 % decoder utilisation, below the 50 % that
  falsifies. Those readings are not trustworthy: the same run read 23 % to
  76 % across repeats, because one stream finishes its 6,000 frames in 1.3 s,
  about as long as `nvidia-smi` averages over. In an exploratory run of one
  stream over four files in a row (7.3 s, not registered), utilisation read
  95 to 100 % (median 100 %) at 4,457 frames per second.
- **Threads and processes perform the same** (99 % and 100 % at 4 and 8
  streams; N2b supported). One CUDA context with a thread per stream costs
  nothing against a context per process, so the GIL is evidently not a
  limit here: PyNvVideoCodec waits on the decoder without holding it.
- **No context cost is established** (N2c inconclusive: 8 processes reach
  92 % of one stream, between the thresholds). Threads, with one context,
  lose the same 8 %, and the exploratory 7 s single-stream run is at the
  multi-stream level, so the drop goes with run length rather than with
  contexts.

Known problems:

- Run length grows with the stream count (1.3 s for one stream, 11 s for
  eight), and the higher one-stream figure may come from the short run, for
  example from clocks; the exploratory long run points that way but is a
  single run.
- `nvidia-smi` utilisation is a coarse, averaged counter; Nsight's GPU metrics,
  which would show the decoder engine directly, need root on this machine.
- HEVC at 1024 px only, NV12 output; with RGB output or K1's kernel the GPU
  work after decode is small (0.01 to 0.02 ms per frame) and would not change
  the picture.

## Results (R1: a coding loop that stays on the GPU)

Every policy experiment coded frames with `cil.policy.stream.FrameStream`:
colour conversion in NumPy on the CPU, and host frames passed to NVENC and
from NVDEC through PyAV. R1 moves the whole loop onto the GPU
([`cil/policy/gpu_stream.py`](../cil/policy/gpu_stream.py)). Predictions R1a
to R1c were registered before any run on real frames (`HYPOTHESES.md`,
commit `671c119`).

How the GPU loop works:

- **Two more CUDA kernels**
  ([`native/cuda/stream_colour.cu`](../native/cuda/stream_colour.cu)): RGB to
  NV12 and NV12 to RGB with bilinear chroma. They do the NumPy reference's
  float32 operations in the same order, with rounding intrinsics that stop
  the compiler from fusing them, and are bit-exact with it on random frames
  from 16 to 1024 px (`tests/test_cuda_kernels.py`).
- **PyNvVideoCodec's encoder with device input, and its decoder.** Same
  preset (P4), tuning (high quality), QP and GOP as the host loop.
- **Zero delay.** PyNvVideoCodec's encoder keeps three frames in flight and
  has no option to stop it; calling `EndEncode` after each frame returns its
  packet at once, and the encoder carries on with P-frames. The decoder held
  each frame until the next packet arrived; marking every packet as a whole
  picture (`CUVID_PKT_ENDOFPICTURE`) makes it return the frame at once.
- **A race, found and fixed.** NVENC reads its input on its own CUDA stream.
  Without a synchronisation after the colour kernel, it sometimes encoded a
  half-written frame: the bitstream differed from run to run and between
  host and device input. The first benchmark run had this bug
  (`results/r1_stream_unsynced.jsonl`, kept for the record); the results
  below are from the fixed code, which gives identical bitstreams run after
  run and from either side (a test checks this).

Setup (`scripts/bench_stream.py`, `scripts/r1_report.py`): 400 frames of
LIBERO's scene camera from B1 (after 38 for warm-up), resized to 160, 360 and
1024 px, HEVC QP 34, 4:2:0, one frame at a time with zero delay, synchronised
after each. Three paths: the host loop (`FrameStream`), the GPU loop with host
frames in and out (a drop-in replacement for `FrameStream`), and the GPU loop
with frames already on the GPU (what a GPU simulator such as Kinetix would
use). Run with the GPU otherwise idle.

![R1: time to encode and decode one frame on the host loop and the GPU loop](../results/fig_r1_stream.png)

| Size | Path | ms per frame (median) | Against host | Bytes per frame | PSNR |
|---|---|---|---|---|---|
| 160 px | host loop (NumPy colour, FFmpeg NVENC) | 0.905 | | 108 | 32.53 dB |
| 160 px | GPU loop, host frames in and out | 0.353 | 2.6 times faster | 108 | 30.66 dB |
| 160 px | GPU loop, frames stay on the GPU | 0.318 | 2.8 times faster | 108 | 30.66 dB |
| 360 px | host loop (NumPy colour, FFmpeg NVENC) | 2.927 | | 264 | 34.63 dB |
| 360 px | GPU loop, host frames in and out | 0.560 | 5.2 times faster | 265 | 32.65 dB |
| 360 px | GPU loop, frames stay on the GPU | 0.450 | 6.5 times faster | 265 | 32.65 dB |
| 1024 px | host loop (NumPy colour, FFmpeg NVENC) | 43.800 | | 713 | 40.08 dB |
| 1024 px | GPU loop, host frames in and out | 3.487 | 12.6 times faster | 714 | 38.10 dB |
| 1024 px | GPU loop, frames stay on the GPU | 2.041 | 21.5 times faster | 714 | 38.10 dB |

| | Prediction | Measured | Status |
|---|---|---|---|
| R1a | At 360 px the drop-in GPU loop takes at most a third of the host loop's time (falsified above two thirds) | 19 % | supported |
| R1b | At 1024 px staying on the GPU is at least 1.5 times faster than the drop-in (falsified below 1.1) | 1.71 times | supported |
| R1c | PSNR within 0.3 dB and bytes within 10 % of the host loop at every size (falsified above 1.0 dB or 25 %) | PSNR 160 px -1.88 dB, 360 px -1.98 dB, 1024 px -1.98 dB; bytes -0.0 %, +0.4 %, +0.1 % | falsified |


What this shows:

- **The GPU loop is 2.6 to 12.6 times faster as a drop-in, and up to 21.5
  times when frames stay on the GPU.** At 360 px, LIBERO's camera size, one
  frame takes 0.56 ms instead of 2.93 ms (R1a supported); for two cameras
  over a 300-step episode that is about 1.4 s saved. At 1024 px the host loop
  takes 43.8 ms a frame, mostly in NumPy's colour conversion, and the GPU
  loop 3.5 ms.
- **At large frames the copies matter** (R1b supported): at 1024 px, keeping
  frames on the GPU saves 1.4 ms of the 3.5, 1.71 times faster. At 160 px
  the difference is 10 %.
- **R1c is falsified, and the cause is an FFmpeg default.** Bytes per frame
  match to within 0.4 %, but the GPU loop's PSNR is 1.9 to 2.0 dB lower at
  every size. FFmpeg's NVENC wrapper with `-rc constqp -qp N` codes intra
  frames at `0.8 N` (its `i_qfactor` defaults to -0.8), so the host loop's
  one keyframe was at QP 27, and every P-frame after it predicts from a
  better picture. PyNvVideoCodec uses N for every frame. In an exploratory
  run (not registered) of the host loop at 360 px with `i_qfactor=1`, its
  keyframe shrank from 8,686 to 3,889 bytes and its PSNR fell to 32.65 dB,
  exactly the GPU loop's.

What this means for the earlier results: every policy experiment (P1 to P4,
X3, T1, B1) and R2 encoded through FFmpeg, so each episode's or GOP's
keyframe was coded at 0.8 times the stated QP and the P-frames at the stated
QP. The comparisons within each experiment are unaffected, since all
conditions share the rule, but "QP 34" there means P-frames at 34 after a
keyframe at 27. E1 and E2 encoded through PyNvVideoCodec at one QP for every
frame.

Known problems:

- The host loop is what the experiments ran, not the fastest possible CPU
  loop: an optimised CPU colour conversion (SIMD, or FFmpeg's swscale) would
  narrow the gap at large frames.
- One stream at a time, synchronised after every frame, as a policy loop
  needs; a batch of cameras could overlap encode and decode.
- HEVC 4:2:0 at QP 34 only; the GPU loop does not implement 4:4:4, packet
  loss or CBR, which `FrameStream` does.
- The GPU loop was benchmarked, not yet used for a policy run.

## Results (v0.1: E1 and E2 on `grid_v01`)

One machine: RTX 5060 Ti, driver 580.196.07, FFmpeg n8.1.4, NVENC through
PyNvVideoCodec 2.2.4. 592 clips (74 levels x 4 rollouts x random and teacher
policy, 256 frames at 30 fps). 120 of 144 cells ran; the 24 AV1 4:4:4 cells were
dropped by the capability probe. E1 has 71,040 rows and E2 70,760, none failed.
Everything below is read from the files in `results/`; intervals are 95 %
bootstrap intervals over clips. E0 is reported in its own section above.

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

![Colour-class error for 4:2:0 and 4:4:4](../results/fig_chroma_colour_error.png)

**H5, velocity against position.** Not decided by this grid. At 256 px and
0.01 bpp, velocity error rises to 1.3 to 1.7 times its floor and position error
to 1.1 to 1.4 times: velocity degrades more, but neither reaches the registered
factor of two at any grid step. At 1024 px neither exceeds 1.07 times its floor.

![Position error against VMAF and PSNR-Y](../results/fig_vmaf_vs_physics.png)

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
- **Provenance.** The E1 manifest records commit `e984b6b` and the E2 manifest
  `12d044c`, both with uncommitted files present. 568 E2 clips were measured at
  `e984b6b` and reused; the 24 affected clips were re-measured at `12d044c`. The first 40 E1 clips ran at `8867238`; later E1 clips ran
  while E2 code was being edited. The E1 measurement path was not changed by
  those edits, but there is no single commit for all E1 rows.
- **VMAF** is CPU libvmaf, not the CUDA build named in the config.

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
only because result files were written before them (code is commit `a34f0c6`).

## Results (R2: random-access decode for training)

A training loader does not read video front to back: it asks for random frames
or short clips, and every request has to decode from the previous keyframe.
R2 measures what that costs against what the keyframes cost in storage. The
predictions R2a to R2d were registered in `HYPOTHESES.md` (commit `cd583cf`)
before any timing.

Setup: 32 clips (first 16 levels x 2 random rollouts) joined into 4 videos of
2,048 frames, encoded by FFmpeg's NVENC wrapper straight to MP4 at constant QP
(28 for H.264 and HEVC, 128 for AV1), 4:2:0, at keyframe intervals 1, 2, 8, 30,
60 and 250, with 0 or 3 B-frames. Two loaders, one process each: PyAV seek with
CPU decode and an upload to the GPU, and PyNvVideoCodec `SimpleDecoder` (NVDEC).
Every sample ends as an RGB uint8 tensor on the GPU. 200 single frames or 100
clips of 16 per repeat at fixed positions, 3 repeats, medians below. Run from
commit `c69aabd`; 360 cells timed, 1,080 rows (`results/r2_random_access.csv`).

![R2: decoded frames per second against stored bits per pixel](../results/fig_r2_storage_throughput.png)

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
  manifest; the code tree was clean at `c69aabd`.

## Results (P1: a hardware codec in front of a robot policy, PushT)

E2 asked whether coded frames still show the right physics. P1 asks the question
that matters to anyone who trains or runs a policy on video: does the policy
still do its task? Every camera frame a frozen policy receives goes through
NVENC and a decoder first, frame by frame as a robot would see it (a keyframe at
the start of the episode, then P-frames, no B-frames, no encoder delay). The
simulator itself never sees a decoded frame. Predictions P1a to P1c were
registered in `HYPOTHESES.md` (commit `6d19f2d`; see the known problems below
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

![P1: PushT success against rate and against PSNR](../results/fig_p1_policy_pusht.png)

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
  became commit `2451aae`, and the hypotheses were committed at 09:39, before
  any condition had finished. During the first condition the wrapper gained a
  task name per stream; nothing it measures changed. The manifest records
  `dirty: True` for that reason.
- One policy, one task, one GPU. Stage B (LIBERO, 360 px, two cameras) is below.

## Results (P2: the same codecs in front of SmolVLA, LIBERO)

Stage B repeats P1 with a larger policy, a different benchmark and larger
frames. Predictions P2a to P2c were registered with P1 (commit `6d19f2d`),
before any LIBERO baseline had been measured.

Setup: the public `lerobot/smolvla_libero` policy on the ten `libero_spatial`
tasks, 50 episodes per task (500 per condition), 4 environments in parallel.
The agent view and the wrist camera, both 360 x 360 px at 20 fps, are coded as
two separate streams, so no padding is needed. The QP ladders, preset, GOP
structure and controls are the same as in P1. There were 20 conditions and
10,000 episodes, and none failed (`results/p2_policy_libero.csv`; per-episode
results are in `results/p2_policy_libero_episodes.csv`).

![P2: LIBERO success against rate and against PSNR](../results/fig_p2_policy_libero.png)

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

![P2: source and delivered frames at HEVC QP 46](../results/fig_p2_frames_hevc_qp46.png)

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
- The manifest records commit `f09a7a8` and `dirty: True`, because it is
  written when the sweep ends. The sweep started at 01:29 on 2026-12-16 from
  `3a13f59`. The commits after that changed only the parsing of control
  conditions and the figure code, not anything the sweep measures.
- One suite (`libero_spatial`), one policy, one GPU.

## Results (P3: SmolVLA on LIBERO with a 96 px camera)

P1 and P2 differ in frame size, policy and task at once. P3 keeps P2's policy,
suite, seeds and harness and changes only the frame size the codec sees. Both
cameras are box-filtered from 360 to 96 px, go through the condition at 96 px
(padded to 160 px for NVENC, as in P1), and are scaled back to 360 px
(bilinear) for the policy. HEVC 4:2:0 only, at the six QPs of P1 and P2.
Predictions P3a to P3c were registered before the full run (`HYPOTHESES.md`;
a pilot of 80 episodes per condition was disclosed there). Their reference is
the 96 px run without a codec (`none_r96`), so a drop is what the codec adds on
top of the smaller camera.

9 conditions, 4,500 episodes, none failed, 5.3 h
(`results/p3_policy_libero_96.csv`; per episode in
`results/p3_policy_libero_96_episodes.csv`). Rates are given per pixel of the
360 px camera, as in P2, and also per pixel actually coded (96 px), and as
kbit/s per camera at 20 fps. PSNR is against the 360 px frame, so it includes
the loss from resizing (27.4 dB without any codec).

| Condition | Success (95 % Wilson) | Drop vs `none_r96`, points | bpp (360 px) | bpp (96 px) | kbit/s per camera | RGB PSNR |
|---|---|---|---|---|---|---|
| Untouched, 360 px | 85.0 % (81.6 to 87.9) | 1.6 (-2.7 to 5.9) | | | | |
| Untouched, 96 px (`none_r96`) | 86.6 % (83.3 to 89.3) | reference | | | | 27.4 dB |
| 4:2:0 round trip, 96 px | 88.2 % (85.1 to 90.7) | -1.6 (-5.7 to 2.5) | | | | 27.3 dB |
| HEVC QP 16 | 86.8 % (83.6 to 89.5) | -0.2 (-4.4 to 4.0) | 0.0435 | 0.612 | 113 | 27.2 dB |
| HEVC QP 22 | 84.6 % (81.2 to 87.5) | 2.0 (-2.4 to 6.4) | 0.0261 | 0.367 | 68 | 27.1 dB |
| HEVC QP 28 | 80.2 % (76.5 to 83.5) | 6.4 (1.8 to 11.0) | 0.0142 | 0.200 | 37 | 26.8 dB |
| HEVC QP 34 | 67.6 % (63.4 to 71.6) | 19.0 (13.9 to 24.1) | 0.0071 | 0.100 | 18 | 26.2 dB |
| HEVC QP 40 | 39.2 % (35.0 to 43.5) | 47.4 (42.2 to 52.6) | 0.0038 | 0.053 | 10 | 25.1 dB |
| HEVC QP 46 | 8.6 % (6.4 to 11.4) | 78.0 (74.1 to 81.9) | 0.0025 | 0.035 | 6.5 | 23.2 dB |

| | Prediction | Measured | Status |
|---|---|---|---|
| P3a | Drop of at least 10 points at QP 34 and at least 20 at QP 46 (falsified below 5 at QP 46) | 19.0 (13.9 to 24.1) and 78.0 (74.1 to 81.9) | supported |
| P3b | Drop below 5 points at QP 16 and 22 (falsified at 10 or more) | -0.2 (-4.4 to 4.0) and 2.0 (-2.4 to 6.4) | supported |
| P3c | 4:2:0 round trip alone: drop below 5 points (falsified at 10 or more) | -1.6 (-5.7 to 2.5) | supported |

What this shows:

- **Frame size explains most of why LIBERO was robust in P2.** With the same
  policy, tasks and seeds, every QP from 28 up costs success at 96 px (QP 28's
  interval just excludes zero), while none did at 360 px. As a share of its
  reference, SmolVLA keeps 93 % at QP 28 and 78 % at QP 34, against 73 % and
  47 % for the PushT policy with HEVC. So the larger policy is somewhat more
  tolerant at the same frame size, but it collapses in the same way at QP 46.
- **The smaller camera costs nothing by itself.** The untouched 96 px run
  (86.6 %) is level with the untouched 360 px run (85.0 %), although its frames
  are at 27.4 dB against the originals. The harm comes from coding the small
  frame, not from losing resolution. The 360 px repeat also agrees with P2's
  84.8 %.
- **Chroma subsampling belongs to the PushT policy, not to the frame size.**
  The 4:2:0 round trip at 96 px costs SmolVLA nothing (-1.6 points), against
  7.2 points for PushT at the same size.
- **For a fixed bit budget, keep the pixels.** At about 20 kbit/s per camera,
  P2's 360 px stream at HEVC QP 46 (21.9 kbit/s, 86.8 %) keeps full success.
  The 96 px stream at QP 34 spends about the same (18 kbit/s) and loses
  19 points. At 360 px the encoder can spend its bits where the task is.
- **Coding is cheaper at 96 px.** Per frame, encode took 0.27 to 0.28 ms and
  decode 0.79 to 0.87 ms (2.1 to 2.2 ms at 360 px in P2). Coded conditions
  took 33.5 to 50.8 min, longer at high QP because failed episodes run to the
  step limit.

Known problems:

- One codec (HEVC) and one suite, as registered. H.264 and AV1 at 96 px were
  not run.
- The policy sees the 96 px frame scaled back up to 360 px, with bilinear
  filtering. A policy trained on 96 px frames could behave differently.
- The manifest records commit `782a95a` and `dirty: True`. It is written when
  the sweep ends; at that point the only changes were untracked files (editor
  settings and this sweep's results), not code.

## Results (P4: latency, CBR and packet loss in front of PushT)

P1 to P3 hold the codec at constant QP with one keyframe per episode and a
perfect link. P4 adds what a streamed camera meets in practice: latency, a
rate controller and lost packets. Same policy, seeds, harness and HEVC 4:2:0
settings as P1 (96 px padded to 160 px). Predictions P4a to P4c were
registered before the run (`HYPOTHESES.md`; the stream code had been checked
on synthetic frames only).

- **Latency:** frames untouched, but the policy receives the frame of 1, 2 or
  4 steps ago (100, 200, 400 ms at 10 fps). The policy runs 8 actions per
  inference on its last 2 observations.
- **CBR:** low-delay CBR with a one-frame buffer (VBV), targeting P1's mean
  HEVC rates at QP 22, 28 and 34 (9.3, 6.6 and 4.9 kbit/s per camera).
- **Loss:** QP 22 with a keyframe every 10 frames (1 s), with 0, 1 and 5 % of
  the P-frame packets dropped at random (keyframes are never dropped). A
  frame whose packet is lost is replaced by the last decoded frame; later
  P-frames then decode against a wrong reference until the next keyframe.

10 conditions, 5,000 episodes, none failed, 7.6 h
(`results/p4_policy_pusht_transport.csv`; per episode in
`results/p4_policy_pusht_transport_episodes.csv`). The drop is against this
sweep's untouched run (61.4 %) unless stated.

| Condition | Success (95 % Wilson) | Drop, points | Rate, kbit/s per camera (bpp) | RGB PSNR |
|---|---|---|---|---|
| Untouched | 61.4 % (57.1 to 65.6) | reference | | |
| 1 step late (100 ms) | 59.8 % (55.4 to 64.0) | 1.6 (-4.5 to 7.7) | | |
| 2 steps late (200 ms) | 59.8 % (55.4 to 64.0) | 1.6 (-4.5 to 7.7) | | |
| 4 steps late (400 ms) | 51.2 % (46.8 to 55.6) | 10.2 (4.1 to 16.3) | | |
| CBR, target 9.3 kbit/s | 47.0 % (42.7 to 51.4) | 14.4 (8.3 to 20.5) | 10.3 (0.112) | 38.4 dB |
| CBR, target 6.6 kbit/s | 48.8 % (44.4 to 53.2) | 12.6 (6.5 to 18.7) | 8.2 (0.089) | 36.9 dB |
| CBR, target 4.9 kbit/s | 45.4 % (41.1 to 49.8) | 16.0 (9.9 to 22.1) | 6.4 (0.069) | 34.6 dB |
| QP 22, keyframe every 10 frames | 50.2 % (45.8 to 54.6) | 11.2 (5.1 to 17.3) | 16.1 (0.175) | 39.6 dB |
| the same, 1 % of P-frames lost | 51.0 % (46.6 to 55.4) | -0.8 (-7.0 to 5.4) against no loss | 16.2 | 38.4 dB |
| the same, 5 % of P-frames lost | 49.8 % (45.4 to 54.2) | 0.4 (-5.8 to 6.6) against no loss | 16.2 | 35.4 dB |

Measured loss was 0.9 % and 4.5 % of all packets (keyframes included); the
decoder reported no errors.

| | Prediction | Measured | Status |
|---|---|---|---|
| P4a | 1 step late costs less than 5 points; 4 steps late at least 10 (falsified below 3 at 4 steps) | 1.6 (-4.5 to 7.7) and 10.2 (4.1 to 16.3) | supported |
| P4b | CBR at least 5 points below P1's constant QP at the matched QP, at each rate (falsified if as good or better at all three) | 47.0 against 49.0 (QP 22), 48.8 against 42.2 (QP 28), 45.4 against 26.8 (QP 34); references 61.4 and 58.6 | inconclusive |
| P4c | 5 % loss costs at least 10 points against no loss; 1 % less than 5 (falsified below 3 at 5 %) | 0.4 (-5.8 to 6.6) and -0.8 (-7.0 to 5.4) | falsified |

What this shows, for this policy:

- **Latency up to 200 ms is free; 400 ms is not.** The policy plans 8 steps
  ahead from its last 2 frames, so a frame 1 or 2 steps old changes little.
  At 4 steps success drops by 10 points; a plausible reason is that the
  block and the agent have moved by the time the plan starts.
- **The rate controller does not matter; the bits do.** CBR overshot its
  targets by 11 to 30 %. Bytes were not recorded per frame here; in a check on
  synthetic frames before the run, the overshoot came from the keyframe, which
  cannot fit a one-frame buffer at these rates. At the rate it actually spent, it lands
  on P1's constant-QP curve: 45.4 % at 0.069 bpp against 42.2 % for QP 28 at
  0.071 bpp, and 48.8 % at 0.089 bpp against about 46 % interpolated. The
  registered comparison, by target rate, therefore flattered CBR at the two
  lower rates, and the prediction failed without being falsified.
- **With a keyframe every second, losing 5 % of packets costs nothing
  measurable.** The losses lower PSNR from 39.6 to 35.4 dB, but each one is
  repaired within a second, and the damage is a slightly stale or smeared
  frame. The prediction I registered assumed that losses would cost more than
  the codec; for this policy they cost nothing measurable. More keyframes alone (QP 22 with a keyframe every 10 frames, 0.175
  bpp) give 50.2 %, close to P1's QP 22 with one keyframe per episode (49.0 %
  at 0.101 bpp).
- **Coding cost is unchanged.** Encode took 0.25 to 0.27 ms and decode 0.81 to
  0.87 ms per frame.

Known problems:

- The comparison with P1 (P4b) is across sweeps: the untouched runs differ by
  2.8 points (61.4 % here, 58.6 % in P1), which is within their intervals.
- Loss is simulated by dropping whole packets at random and holding the last
  frame. Real links lose bursts of packets, and real receivers may use error
  concealment or ask for a keyframe.
- Latency was simulated without coding (frames untouched), and only in whole
  steps of 100 ms.
- The manifest records commit `93b462b`, because it is written when the
  sweep ends. The sweep started at 10:16 from `782a95a`. The commits after
  that changed the report figure and added the T1 training module, which the
  evaluation does not import.

## Results (T1: fine-tuning the PushT policy on coded frames)

P1 to P4 treat the policy as fixed. T1 asks whether its sensitivity to the
codec is a property of the data it was trained on, which would make the fix a
data augmentation rather than a codec setting. Predictions T1a to T1d were
registered before any training or evaluation (`HYPOTHESES.md`, commit
`93b462b`).

Setup (`configs/experiments/t1_finetune_pusht.yaml`): two fine-tunes of
`lerobot/diffusion_pusht` on `lerobot/pusht_image` (206 demonstrations, 25,650
frames), identical apart from the images.

- **Clean:** frames as recorded. This is the control for the effect of
  fine-tuning itself.
- **Coded:** each demonstration passed through one of five levels as one
  stream, exactly as the evaluation harness codes a camera: untouched (42
  demonstrations), 4:2:0 round trip, and HEVC 4:2:0 at QP 22, 34 and 46 (41
  each). Mean RGB PSNR of the training frames: 40.3 dB (4:2:0), 38.9 dB
  (QP 22), 35.0 dB (QP 34), 28.3 dB (QP 46).

LeRobot's stock recipe (Adam, lr 1e-4, 500 warm-up steps, cosine decay),
batch 64, 20,000 steps (about 50 passes over the data), seed 1000; 47 min per
arm on this GPU, so the registered step reduction was not needed. The
normalisation of the public checkpoint is kept unchanged. Each policy was then
evaluated like P1 (500 episodes, seeds 1000 to 1499): untouched, 4:2:0 round
trip, and HEVC 4:2:0 at QP 28, 34 and 40. QP 34 is in the coded training data.
QP 28 and 40 are not, but each lies between two levels that are (22 and 34,
34 and 46), so "unseen" here means interpolation, not extrapolation. A drop is
against the same policy's untouched run, and the two policies are compared as
independent samples.

10 evaluation conditions, 5,000 episodes, none failed, 7.6 h
(`results/t1_eval_clean.csv`, `results/t1_eval_coded.csv`, per episode in
`results/t1_eval_*_episodes.csv`; analysis in `results/t1_analysis.json`).

![T1: success of the public, clean-fine-tuned and coded-fine-tuned policies](../results/fig_t1_finetune.png)

| Condition | Clean fine-tune: success, drop | Coded fine-tune: success, drop | Coded loses less by, points |
|---|---|---|---|
| Untouched | 61.0 % | 62.4 % | |
| 4:2:0 round trip | 45.4 %, 15.6 (9.5 to 21.7) | 53.4 %, 9.0 (2.9 to 15.1) | 6.6 (-2.0 to 15.2) |
| HEVC QP 28 (not in training) | 39.6 %, 21.4 (15.3 to 27.5) | 39.8 %, 22.6 (16.6 to 28.6) | -1.2 (-9.7 to 7.3) |
| HEVC QP 34 (in training) | 25.4 %, 35.6 (29.9 to 41.3) | 35.2 %, 27.2 (21.2 to 33.2) | 8.4 (0.1 to 16.7) |
| HEVC QP 40 (not in training) | 13.8 %, 47.2 (42.0 to 52.4) | 23.0 %, 39.4 (33.8 to 45.0) | 7.8 (0.1 to 15.5) |

| | Prediction | Measured | Status |
|---|---|---|---|
| T1a | Mean drop over QP 28, 34, 40 at least 10 points smaller for the coded policy (falsified below 3) | 34.7 against 29.7; difference 5.0 (-1.8 to 11.8) | inconclusive |
| T1b | At QP 28 and at QP 40, at least 5 points smaller (falsified if smaller at neither) | -1.2 (-9.7 to 7.3) and 7.8 (0.1 to 15.5) | inconclusive |
| T1c | Coded policy's 4:2:0 drop below 3 points (falsified at 7 or more) | 9.0 (2.9 to 15.1) | falsified |
| T1d | Coded policy's untouched success at most 5 points below the clean policy's (falsified at 10 or more) | -1.4 (-7.4 to 4.6) below | supported |


What this shows, for this policy:

- **Fine-tuning by itself changes little.** The clean fine-tune succeeds
  61.0 % untouched, against 58.6 % (P1) and 61.4 % (P4) for the public
  checkpoint, and its drops under HEVC (21.4, 35.6 and 47.2 points at QP 28,
  34 and 40) are close to P1's (16.4, 31.8 and 45.6). So the comparison below
  is between two policies that differ only in their training images.
- **Coded training data helps at the harsher QPs, and only partly.** At QP 34
  and 40 the coded policy loses about 8 points less (8.4 and 7.8, both
  intervals just above zero): it keeps 56 % and 37 % of its untouched success,
  against 42 % and 23 % for the clean policy. At QP 28 there is no gain at all
  (-1.2 points). Averaged over the three QPs the gain is 5.0 points (-1.8 to
  11.8), half of what T1a predicted. Most of the harm remains: at QP 40 the
  coded policy still loses 39 points. For this policy, most of what HEVC
  removes at these QPs is information the policy cannot learn to do without
  from 206 coded demonstrations.
- **Unseen QPs:** the gain at QP 40 (not in training) is as large as at QP 34
  (in training), so it is not limited to the exact QP seen. The absence of a
  gain at QP 28 is not explained by this run.
- **Chroma:** the 4:2:0 round trip costs the coded policy 9.0 points, against
  15.6 for the clean one (gain 6.6, -2.0 to 15.2) and 8.4 for the public
  checkpoint in P1. The registered prediction (below 3 points) is falsified:
  training on 4:2:0 frames does not remove the chroma sensitivity of finding 2.
- **No cost on clean frames.** The coded policy succeeds 62.4 % untouched,
  1.4 points above the clean policy (-7.4 to 4.6 as a cost). Training on coded
  frames is free where it does not help.

Known problems:

- One training run per arm (one seed); the difference between two
  fine-tunes includes training noise that is not measured here.
- 20,000 steps from the public checkpoint, not training from scratch; a
  policy trained on coded data from the start could do better or worse.
- The coded data mixes five levels, each on about a fifth of the
  demonstrations; which levels matter is not separated, and a larger share of
  harsh levels could help more.
- The untouched references of the two policies are measured separately (500
  episodes each, about ±4 points).
- The manifests record commits `5896ef8` (clean evaluation) and `9967514`
  (coded) with `dirty: True`, because they are written when each evaluation
  ends. Between `93b462b` (the harness) and those commits only report code,
  B1 configs and the README changed; the policy, runner and codec code did
  not. The watcher wrote both training logs to one file
  (`cache/t1_train_.log`, not committed), a bug in the watcher script.

## Results (B1: the same settings on three more LIBERO suites)

P2 and P3 used one LIBERO suite, `libero_spatial`. B1 asks whether their two
main findings hold on the other three suites the same SmolVLA checkpoint was
trained on: at 360 px even the harshest QP is harmless, and at 96 px a
moderate QP is not. The suites are `libero_object` (pick and place of
household objects), `libero_goal` (one scene, different goals) and `libero_10`
(long-horizon, two-step tasks, up to 520 control steps against 220 to 300 for
the others). Predictions B1a to B1c were registered before any run
(`HYPOTHESES.md`, commit `5896ef8`); the suites had only been built and reset
without a policy.

Setup (`configs/experiments/b1_libero_{object,goal,10}.yaml`): P2's policy,
harness, seeds and codec settings; 32 episodes per task, 10 tasks, so 320
episodes per condition (500 in P2 and P3), and intervals on a drop of about
±6 points. Four conditions per suite:

- untouched at 360 px, the reference for
- HEVC 4:2:0 QP 46 at 360 px (P2's harshest setting);
- untouched at 96 px (box-filtered, as P3), the reference for
- HEVC 4:2:0 QP 34 at 96 px, padded to 160 px (P3's first clearly harmful QP).

12 conditions, 3,840 episodes, none failed, 5.1 h
(`results/b1_libero_*.csv`; per episode in `results/b1_libero_*_episodes.csv`;
analysis in `results/b1_analysis.json`). The `libero_spatial` row repeats P3
(untouched and 96 px runs, which share one reference) and P2 (QP 46), so its
QP 46 drop is against P3's untouched run: -1.8 points, against -2.0 in P2. It
is shown for comparison and does not enter the verdicts.

![B1: success of the four conditions on four LIBERO suites](../results/fig_b1_suites.png)

| Suite | Untouched, 360 px | HEVC QP 46, 360 px | Untouched, 96 px | HEVC QP 34, 96 px |
|---|---|---|---|---|
| `libero_object` | 89.7 % (85.9 to 92.6) | 91.9 % (88.4 to 94.4) | 85.3 % (81.0 to 88.8) | 55.9 % (50.5 to 61.3) |
| `libero_goal` | 89.1 % (85.2 to 92.0) | 87.2 % (83.1 to 90.4) | 86.9 % (82.7 to 90.1) | 86.9 % (82.7 to 90.1) |
| `libero_10` | 73.4 % (68.3 to 78.0) | 58.4 % (53.0 to 63.7) | 69.4 % (64.1 to 74.2) | 43.4 % (38.1 to 48.9) |
| `libero_spatial` (P2, P3; 500 episodes) | 85.0 % (81.6 to 87.9) | 86.8 % (83.6 to 89.5) | 86.6 % (83.3 to 89.3) | 67.6 % (63.4 to 71.6) |

| Suite | QP 46 at 360 px vs untouched 360 px (B1a) | QP 34 at 96 px vs untouched 96 px (B1b) | 96 px vs 360 px, both untouched (B1c) |
|---|---|---|---|
| `libero_object` | -2.2 (-6.7 to 2.3) | 29.4 (22.7 to 36.1) | 4.4 (-0.7 to 9.5) |
| `libero_goal` | 1.9 (-3.1 to 6.9) | 0.0 (-5.2 to 5.2) | 2.2 (-2.9 to 7.2) |
| `libero_10` | 15.0 (7.7 to 22.3) | 25.9 (18.5 to 33.4) | 4.1 (-2.9 to 11.1) |
| `libero_spatial` (P2, P3; 500 episodes) | -1.8 (-6.1 to 2.5) | 19.0 (13.9 to 24.1) | -1.6 (-5.9 to 2.7) |

| | Prediction | Measured drops, points | Status |
|---|---|---|---|
| B1a | HEVC QP 46 at 360 px costs less than 5 points in each suite (falsified at 10 or more in any) | object -2.2, goal 1.9, 10 15.0 | falsified |
| B1b | HEVC QP 34 at 96 px costs at least 10 points in each suite (falsified below 5 in every suite) | object 29.4, goal 0.0, 10 25.9 | inconclusive |
| B1c | Untouched 96 px within 5 points of untouched 360 px in each suite (falsified at 10 or more below in any) | object 4.4, goal 2.2, 10 4.1 | supported |

Bit rates at QP 46, 360 px: 0.0064 to 0.0093 bpp (16.6 to 24.0 kbit/s per
camera; 21.9 on `libero_spatial`). At QP 34, 96 px: 0.0054 to 0.0077 bpp per
360 px pixel (14.1 to 20.0 kbit/s; 18 on `libero_spatial`).

What this shows:

- **At 360 px the harshest QP is harmless on the short suites, not on the
  long one.** QP 46 costs -2.2 points on object and 1.9 on goal, but 15.0 on
  `libero_10` (7.7 to 22.3): success falls from 73.4 % to 58.4 %. B1a is
  falsified. `libero_10`'s tasks chain two sub-tasks and run up to 520 steps,
  so a small error per frame has more steps to build up, as it does for PushT
  against the open-loop Kinetix measurement. The run does not test this
  explanation; it also has the lowest rate of the three (16.6 kbit/s).
- **At 96 px a moderate QP harms two of three suites.** QP 34 costs 29.4
  points on object (22.7 to 36.1) and 25.9 on `libero_10` (18.5 to 33.4),
  more than the 19.0 on `libero_spatial`; on goal it costs nothing (0.0,
  -5.2 to 5.2). B1b is inconclusive: it holds in two suites and is falsified
  in none, but goal is a clear exception. The run does not say why. One
  possible reason: object tasks hinge on telling small grocery items apart
  by their labels, while goal tasks use large, distinct fixtures in one fixed
  scene.
- **The smaller camera costs little by itself:** the untouched 96 px run is
  within 4.4 points of 360 px on every suite (B1c supported), so the 96 px
  drops measure coding, not resizing. All three point estimates are
  positive, though (2.2 to 4.4), where `libero_spatial` showed -1.6.
- **Baselines differ.** Untouched success is 89.7 % on object, 89.1 % on goal
  and 73.4 % on `libero_10` (85.0 % on `libero_spatial`). As a share of the
  reference, QP 34 at 96 px keeps 66 % on object, 63 % on `libero_10`, 100 %
  on goal and 78 % on `libero_spatial`; the ranking is the same as in points.
- **Run time:** coded conditions took longer than untouched ones on every
  suite (on `libero_10` 49 and 45 min against 28 and 31), partly from the
  codec itself (also on goal, where success did not change) and partly from
  failed episodes running to the step limit.

Known problems:

- 320 episodes per condition, not 500: the intervals are wider than in P2 and
  P3, and a cost of 5 points cannot be told from zero in a single suite.
- Two settings per suite, HEVC only, as registered. The full QP sweep of P2
  and P3 was not repeated, so where `libero_10` starts to lose at 360 px is
  not known.
- One checkpoint, trained on all four suites. A policy trained on one suite
  only could be more or less sensitive.
- The manifests record commits `1c8f2e4` (object, goal) and `938e265`
  (`libero_10`) with `dirty: True`, because they are written when each suite
  ends. During the sweep only the README, `HYPOTHESES.md`, report code and
  the trace scripts changed; the policy, runner and codec code did not.
- No restarts or stalls (`cache/watch/events.log`).

## Results (S1: the headline results on two more seed sets)

Every policy condition above ran once, on episode seeds from 1000. S1 reruns
the six conditions the headline findings rest on (LIBERO `libero_spatial`
untouched and HEVC QP 46 at 360 px, untouched and HEVC QP 34 at 96 px; PushT
untouched and HEVC QP 34) on seeds from 2000 and from 3000, 500 episodes
each, everything else as P1 to P3 (`configs/experiments/s1_*.yaml`,
`scripts/s1_report.py`). Predictions S1a to S1d were registered before the
runs (`HYPOTHESES.md`, commit `671c119`). 6,000 episodes, about 7 hours.

![S1: success of the six headline conditions on three episode-seed sets](../results/fig_s1_seeds.png)

| Condition | Seeds from 1000 | from 2000 | from 3000 | Span |
|---|---|---|---|---|
| LIBERO untouched, 360 px | 85.0 % | 84.4 % | 84.4 % | 0.6 |
| LIBERO HEVC QP 46, 360 px | 86.8 % | 83.8 % | 83.6 % | 3.2 |
| LIBERO untouched, 96 px | 86.6 % | 85.8 % | 86.0 % | 0.8 |
| LIBERO HEVC QP 34, 96 px | 67.6 % | 72.6 % | 70.4 % | 5.0 |
| PushT untouched | 58.6 % | 59.8 % | 64.4 % | 5.8 |
| PushT HEVC QP 34 | 26.8 % | 22.8 % | 26.8 % | 4.0 |

| Cost against its untouched reference | Seeds from 1000 | from 2000 | from 3000 |
|---|---|---|---|
| LIBERO HEVC QP 46, 360 px | -1.8 (-6.1 to 2.5) | 0.6 (-3.9 to 5.1) | 0.8 (-3.7 to 5.3) |
| LIBERO HEVC QP 34, 96 px | 19.0 (13.9 to 24.1) | 13.2 (8.2 to 18.2) | 15.6 (10.6 to 20.6) |
| PushT HEVC QP 34 | 31.8 (26.0 to 37.6) | 37.0 (31.3 to 42.7) | 37.6 (31.9 to 43.3) |

| | Prediction | Measured | Status |
|---|---|---|---|
| S1a | LIBERO QP 46 at 360 px costs under 5 points in each new seed set (falsified at 10) | 0.6, 0.8 | supported |
| S1b | LIBERO QP 34 at 96 px costs at least 10 (falsified under 5) | 13.2, 15.6 | supported |
| S1c | PushT QP 34 costs at least 20 (falsified under 10) | 37.0, 37.6 | supported |
| S1d | Every condition spans at most 8 points over three seed sets (falsified above 15) | largest 5.8 | supported |


Costs are in points against the untouched condition of the same seed set,
with 95 % normal intervals. For seeds from 1000 the LIBERO references come
from P3 (the run that had both frame sizes), so the QP 46 row there mixes P2
and P3; P2's own reference gives -2.0.

What this shows:

- **All four predictions hold.** QP 46 at 360 px stays free (0.6 and 0.8
  points), QP 34 at 96 px stays harmful (13.2 and 15.6, intervals clear of
  zero), and PushT at QP 34 stays broken (37.0 and 37.6).
- **Seed sets move success by at most 5.8 points**, about what 500 episodes
  allow by chance (a 95 % interval is about ±4 points at 50 to 85 %). The
  largest span is the untouched PushT policy (58.6 to 64.4 %), whose
  baseline was already known to wander (DETAILS, lessons).
- **The 96 px drop was a little high on the first seeds.** 19.0 points there,
  13.2 and 15.6 here; the finding stands, its size is about 13 to 19 points.

Known problems:

- Three seed sets of one policy checkpoint each; the checkpoints themselves
  were not retrained.
- LIBERO `libero_spatial` and PushT only; B1's other suites ran once.
- The keyframe-QP note from R1 applies here as in P1 to P3.
