# Details

The longer version of the [README](../README.md): every finding with its
numbers, all recommended settings, the comparison between benchmarks, lessons
from running it, every run command and the next steps. Tables, intervals and
known problems per experiment are in [RESULTS.md](RESULTS.md).

## Findings

The same results in more detail, with links to each experiment's section of
[RESULTS.md](RESULTS.md).

1. **The size of the frame the codec sees decides whether a QP is safe.** At
   360 px, SmolVLA on LIBERO is untouched by every codec and QP tested: 85 to
   87 % success at about 28 dB and 0.01 bits per pixel, against 84.8 %
   untouched. With the same policy, tasks and seeds but the camera reduced to
   96 px before coding (P3), HEVC costs 6.4 points at QP 28, 19.0 at QP 34 and
   78.0 at QP 46, against the 96 px run without a codec (86.6 %). Reducing the
   camera to 96 px costs nothing by itself. The PushT policy, which sees 96 px
   frames, falls the same way: from 58.6 % to 2 to 5 % at QP 46. Two registered
   predictions failed on the way here: P1a (PushT is unharmed at moderate QP)
   and P2b (the harshest QP breaks LIBERO at 360 px).
   Three more LIBERO suites (B1) mostly agree. At 360 px, QP 46 costs nothing
   on `libero_object` (-2.2 points, interval -6.7 to 2.3) or `libero_goal`
   (1.9, -3.1 to 6.9), but 15.0 on the long-horizon `libero_10` (7.7 to
   22.3), whose tasks chain two steps over up to 520 control steps: a third
   registered prediction (B1a) failed there. At 96 px, QP 34 costs 29.4 points
   on object (22.7 to 36.1) and 25.9 on `libero_10` (18.5 to 33.4), but none
   on goal (0.0, -5.2 to 5.2). One possible reason, not tested: object tasks
   hinge on telling small grocery items apart by their labels, goal tasks on
   large, distinct fixtures.
   [P1](RESULTS.md#results-p1-a-hardware-codec-in-front-of-a-robot-policy-pusht),
   [P2](RESULTS.md#results-p2-the-same-codecs-in-front-of-smolvla-libero),
   [P3](RESULTS.md#results-p3-smolvla-on-libero-with-a-96-px-camera),
   [B1](RESULTS.md#results-b1-the-same-settings-on-three-more-libero-suites)
2. **At small frames, the first thing lost is colour.** A 4:2:0 round trip with
   no codec at all costs PushT (96 px) 7.2 points (2.8 to 11.6). HEVC 4:4:4
   recovers 6 to 9 points at every QP tested, and at QP 16 and 22 it matches
   the untouched run. This one is specific to the policy: SmolVLA with a 96 px
   camera loses nothing to 4:2:0 alone (-1.6 points, -5.7 to 2.5). Kinetix at 256 px shows the same thing in the physics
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
   memory, the copies take 65 to 93 % of the time. An Nsight Systems trace
   (N1) puts it at 89 % and shows the GPU busy for under half of it: the rest
   is the host staging pageable memory. Pinned host and device buffers,
   allocated once, cut the copy time by 72 % and lift that path from 983 to
   3,034 frames per second, 62 % of zero copy. A fused CUDA kernel from the
   decoder's NV12 surface to a normalised float32 tensor replaces six
   kernels with one (11 % of their GPU time) and makes decode-to-tensor 1.69
   times faster (K1). One stream already keeps NVDEC busy: 2 to 8 streams, as
   threads or processes, give 0.92 times its frames per second (N2).
   [N1](RESULTS.md#results-n1-an-nsight-systems-trace-of-the-decode-paths-and-a-fix),
   [K1](RESULTS.md#results-k1-a-fused-cuda-kernel-from-nv12-to-a-model-ready-tensor),
   [N2](RESULTS.md#results-n2-several-decode-streams-in-one-process-or-in-many).
   At 256 px with several
   streams, software decode is faster. For sampling random frames during
   training, a keyframe every 8 frames gives 12.5 times the throughput of one
   every 250 frames, for 1.7 times the bits.
6. **Coding cost in the control loop is small.** Encoding took 0.2 to 0.4 ms
   and decoding 0.8 to 2.2 ms per frame, against about 150 ms for one PushT
   step of 8 environments and the policy.
   Moved onto the GPU, with two CUDA colour kernels bit-exact with the NumPy
   reference and PyNvVideoCodec at zero delay, the whole encode-decode round
   trip of one frame takes 0.56 ms instead of 2.93 at 360 px, and 2.0 ms
   instead of 43.8 at 1024 px with frames already on the GPU (R1). R1 also
   found that FFmpeg's NVENC codes intra frames at 0.8 times a constant QP,
   which the policy experiments therefore did for each episode's keyframe.
   [R1](RESULTS.md#results-r1-a-coding-loop-that-stays-on-the-gpu)
7. **For a fixed bit budget, keep the pixels and raise the QP.** At about
   20 kbit/s per camera, LIBERO at 360 px and HEVC QP 46 keeps its full
   success (86.8 %). Reducing the camera to 96 px and coding it at QP 34 spends
   about the same (18 kbit/s) and loses 19 points.
8. **On the link, delay and the bit count matter; the rate controller and
   occasional losses do not.** For PushT, frames up to 200 ms late cost
   nothing measurable, 400 ms costs 10.2 points (4.1 to 16.3). Low-delay CBR
   lands on the constant-QP curve at the rate it actually spends. With a
   keyframe every second, losing 5 % of P-frame packets costs 0.4 points
   (-5.8 to 6.6); the prediction that losses would cost at least 10 (P4c) was
   falsified. [P4](RESULTS.md#results-p4-latency-cbr-and-packet-loss-in-front-of-pusht)
9. **Training on coded frames softens the harm but does not remove it.**
   Fine-tuning the PushT policy on demonstrations coded at a few QPs cuts its
   loss by 8.4 points at HEVC QP 34 and 7.8 at QP 40 (QP 40 was not in the
   training data), at no cost on clean frames. It gains nothing at QP 28,
   still loses 39 points at QP 40, and still loses 9.0 points to 4:2:0 alone
   (the prediction was below 3). For this policy the QP, and the frame size,
   remain the main levers.
   [T1](RESULTS.md#results-t1-fine-tuning-the-pusht-policy-on-coded-frames)

## Recommended settings (this machine and these workloads)

| Situation | Setting | Evidence |
|---|---|---|
| A lossy link to a policy | Keyframe every second; keep camera-to-action latency at or below about 200 ms | P4 |
| Streaming small camera frames (around 100 px) to a policy | HEVC 4:4:4 at QP 22 or below; avoid 4:2:0 | X3 |
| Streaming 360 px frames to a SmolVLA-like policy | AV1 4:2:0 even at QP 224 (about 0.011 bpp, or about 30 kbit/s per camera at 20 fps), after checking with that policy | P2 |
| A camera link with a fixed bit budget | Keep the full frame and raise the QP; do not shrink the frame to save bits | P2 against P3 |
| A policy that will see coded frames | Include coded demonstrations in fine-tuning (free on clean frames, about 8 points back at harsh QPs), but still choose the QP as if it were not there | T1 |
| Any new policy | Measure closed-loop success before choosing a QP; do not set it from PSNR or VMAF | P1 against P2; H3 |
| Training data, random single frames or 16-frame clips | Keyframe every 8 frames; NVDEC from 1024 px up, CPU decode at 256 px | R2 |
| Training data, read sequentially | Long keyframe interval (250) | R2 |
| A loader that must hand decoded frames over on the host | Pinned host and device buffers, allocated once (a small ring); better, keep frames on the GPU | N1 |
| Decoded frames to model input | NVDEC's NV12 output and one fused kernel for colour, layout and normalisation | K1 |
| Many videos to decode at once | One decode stream fills NVDEC; threads and processes do equally well; put the parallelism after decode | N2 |
| Coding camera frames in a control loop | Keep the loop on the GPU (colour kernels, device-input NVENC, zero delay); set the keyframe QP explicitly, as FFmpeg's NVENC uses 0.8 times a constant QP | R1 |
| Storage and transmission | AV1 where it can be decoded; no B-frames at constant QP | E1 (H2) |

## Kinetix, PushT and LIBERO compared

| | Kinetix (E1, E2) | PushT (P1, X3) | LIBERO (P2) | LIBERO at 96 px (P3) | Other LIBERO suites (B1) |
|---|---|---|---|---|---|
| What is measured | Position, velocity and contact recovered from coded frames by a fixed estimator, against the simulator's ground truth | Closed-loop success of a diffusion policy | Closed-loop success of a vision-language-action policy (SmolVLA) | As P2 | As P2, on the object, goal and long-horizon suites; 320 episodes at four settings |
| Frames | 256, 512 and 1024 px at 30 fps, coded as clips after the run | One camera at 96 px, 10 fps, coded live | Two cameras at 360 px, 20 fps, coded live | P2's cameras reduced to 96 px, coded, scaled back to 360 px | As P2, and as P3 |
| Does an error feed back? | No | Yes | Yes | Yes | Yes |
| At the harshest QP | Errors mostly stay below twice the lossless floor; 3 of 20 configurations at 256 px pass it | Success 58.6 % falls to 2 to 5 % | No change (85 to 87 %) | Success 86.6 % falls to 8.6 % (HEVC) | 360 px, QP 46: no change on object and goal; 73.4 % falls to 58.4 % on long-horizon |
| 96 px, HEVC QP 34 | Not tested | Success 58.6 % falls to 26.8 % (PushT's own 96 px) | Not tested | 86.6 % falls to 67.6 % | Object: 85.3 % falls to 55.9 %. Long-horizon: 69.4 % falls to 43.4 %. Goal: no change |
| 4:2:0 alone | Colour-class error stays at 0.41 % at 256 px; nothing at 1024 px | -7.2 points | No change | No change | Not tested |

What carries over between the three:

- **Frame size is the strongest common factor.** Damage from both quantisation
  and chroma subsampling shows up at 96 px and 256 px and fades by 360 px and
  1024 px. One explanation fits all three: at the same QP, a small frame loses
  a larger share of the pixels that carry the task (the T-block's edge in
  PushT, outlines and small entities in Kinetix). B1 adds that how much it
  matters depends on the task: at 96 px, QP 34 costs 29 points on LIBERO's
  object suite and nothing on its goal suite.
- **An open-loop measurement understates closed-loop harm.** At comparable
  QPs, Kinetix position and velocity errors mostly stay below twice their
  lossless floor, but the PushT policy loses most of its success. A small per-frame error that feeds back
  through the policy builds up over an episode of 300 steps. B1 points the
  same way within LIBERO: at 360 px, QP 46 harms only the long-horizon suite,
  whose episodes run up to 520 steps.
- **A large pretrained policy tolerates somewhat more, but not at 96 px.**
  P3 tested this by reducing LIBERO's cameras to 96 px. SmolVLA then loses
  success to quantisation much as PushT does, if a little later: 93 % of its
  reference at QP 28 and 78 % at QP 34, against 73 % and 47 % for
  PushT with HEVC. Frame size, not the policy, explains most of the difference between
  P1 and P2. The chroma effect does stay with the PushT policy (finding 2).

## Lessons from running it

- **A VBR rate grid does not spread on synthetic content.** At preset P4,
  NVENC stayed below about 0.03 bpp at 1024 px for every target up to 0.40.
  The grid was re-registered as constant QP, and labelled as not blind.
- **Nsight Systems runs without root.** The CLI unpacks from NVIDIA's CUDA apt
  repository with `dpkg -x`; CUDA, NVTX and NVDEC tracing work, CPU sampling
  does not (`perf_event_paranoid` 4).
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
  untouched PushT run, repeated, gave 58.6 % and then 56.4 %. S1 reran the six
  headline conditions on two more seed sets: success moved by at most
  5.8 points, and every headline finding held.
- **Simulator workers set the batch size.** With 50 parallel PushT
  environments at about 1 GB each, the run was killed for running out of
  memory. The sweeps use 4 to 8 environments, which also stays within the
  limit of 8 encoder sessions.

## Limitations

One GPU model and driver; only simulators; constant QP with no network, rate
control or packet loss; one run of each condition; one LIBERO suite
(`libero_spatial`) for the full sweeps, with three more checked at four
settings in B1. The PushT baseline (58.6 %) is below its model card's
65.4 %, and the cause was not found. Every comparison is therefore made against
the untouched run of the same sweep. The E0 multi-stream design (one CUDA
context per process) and the ARM platforms are recorded as not run. The
The Nsight Systems traces (N1, K1, N2) have no CPU sampling or GPU metrics (both need root here).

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

The policy experiments (P1 to P4, X3, T1, B1) run LeRobot's own `lerobot-eval` in a
separate environment, with every camera frame passed through the codec
(`cil/policy/`):

```bash
uv venv cache/envs/lerobot --python 3.12
uv pip install --python cache/envs/lerobot/bin/python -r envs/lerobot/requirements.in
uv run cil run configs/experiments/p1_policy_pusht.yaml --tiny   # 2 conditions, 8 episodes
uv run cil run configs/experiments/p2_policy_libero.yaml         # full LIBERO sweep, about 12 h
uv run cil run configs/experiments/p3_policy_libero_96.yaml      # LIBERO with a 96 px camera, about 5.3 h
uv run cil run configs/experiments/p4_policy_pusht_transport.yaml # PushT with CBR, delay and loss, about 7.6 h
cache/envs/lerobot/bin/python -m cil.policy.finetune build configs/experiments/t1_finetune_pusht.yaml
cache/envs/lerobot/bin/python -m cil.policy.finetune train configs/experiments/t1_finetune_pusht.yaml clean  # and coded
uv run cil run configs/experiments/t1_eval_clean.yaml            # and t1_eval_coded.yaml, about 3.8 h each
uv run cil report --experiment p2                                # analysis JSON and figure (also t1, b1)
uv run cil report --experiment overview                          # front-page figure
uv run cil run configs/experiments/b1_libero_object.yaml         # and b1_libero_goal, b1_libero_10; 1.3, 1.2 and 2.6 h
scripts/trace_decode.sh && uv run python scripts/trace_report.py # N1 and K1, Nsight Systems traces, under a minute
scripts/trace_streams.sh && uv run python scripts/streams_report.py # N2, 1 to 8 decode streams
uv run python scripts/bench_stream.py > results/r1_stream.jsonl && uv run python scripts/r1_report.py  # R1
for c in configs/experiments/s1_*.yaml; do uv run cil run $c; done && uv run python scripts/s1_report.py  # S1
```

A full sweep takes about 16 h (P1), 12 h (P2), 5.3 h (P3), 7.6 h (P4), 4.5 h (X3), 5.1 h (B1) or 9.2 h (T1: 1.6 h training, 7.6 h evaluation) on this machine.
Every finished condition is kept under `cache/<experiment>/`, so a stopped
sweep continues where it left off; `--conditions` runs a subset.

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

## Next steps

In the order I would do them:

1. **Separate frame size from the policy.** Done in P3 (LIBERO reduced to
   96 px): frame size explains most of the difference. Rendering PushT at
   360 px would test the same thing from the other side.
2. **Realistic transport.** Done in P4 for PushT (delay, CBR, random packet
   loss). Still to do: bursty loss, and the end-to-end latency of a real link.
3. **Training on coded frames.** Done in T1 for PushT: it recovers about
   8 points at harsh QPs and costs nothing, so the fix stays mostly a codec
   setting. Still to do: several seeds per arm, a larger share of harsh
   levels in the training data, and training from scratch.
4. **Breadth.** Partly done in B1: the other LIBERO suites at four settings.
   Still to do: the full QP grid on them, and a larger policy (pi0.5). Headline conditions repeated on three seed sets in S1;
   still to do: repeat the rest, and find
   why the PushT baseline is below its model card.
5. **The GPU-only path (R1).** Encode from simulator tensors already on the
   GPU, without a copy through the host. Measure E0 with several decoders in
   one process. Done in R1 (the coding loop on the GPU, 5 to 21 times
   faster) and N2 (one stream fills NVDEC). Still to do: run a policy sweep
   through the GPU loop, and encode straight from Kinetix's JAX arrays.
6. **Other hardware.** A data-centre GPU and Jetson/ARM (X1), with the NEON and
   CUDA colour-conversion kernels.
7. **Metric clean-up.** Replace or drop Kinetix's contact-timing metric, which
   is not monotonic in bitrate and carries about half of the H3 counterexamples.
