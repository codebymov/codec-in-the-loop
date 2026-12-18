# codec-in-the-loop

Robot cameras stream video, and that video is compressed on its way to
storage, a training loader or the controller. Does the robot still work? I put
NVIDIA's hardware codecs (NVENC and NVDEC; H.264, HEVC, AV1) between the
simulator and the policy, and measured the cost in task success, physics error
and decode time.

![The same task and seed: the policy sees untouched frames and succeeds; it sees 96 px frames coded at HEVC QP 34 and runs out of time](docs/media/rollout_libero_object.gif)

*SmolVLA, "pick up the alphabet soup and place it in the basket", same seed.
Left: untouched camera, success in 6.7 s. Right: the same camera shrunk to
96 px and coded at HEVC QP 34, at about 20 kbit/s; the policy never finds
the can. Top: scene camera, bottom: wrist camera, both as the policy sees
them.*

## What I found

1. **Frame size decides whether a QP is safe, not the codec.** At 360 px,
   even HEVC QP 46 (about 22 kbit/s per camera) costs SmolVLA nothing on three
   of four LIBERO suites. Shrunk to 96 px, QP 34 costs 19 to 29 points on
   three of them. Both hold on two more sets of episode seeds, where seeds
   moved success by at most 6 points.
2. **PSNR and VMAF do not predict it.** Across about 70,000 coded physics
   clips, VMAF correlates with the position error at only -0.10 to -0.17, and
   the same 28 dB means full success for one policy and collapse for another.
3. **For a fixed bit budget, keep the pixels and raise the QP.** 360 px at
   QP 46 keeps full success; 96 px at QP 34 spends the same bits and loses
   19 points.
4. **Long tasks are more fragile.** On the long-horizon suite, QP 46 at
   360 px costs 15 points: small errors have 520 steps to build up.
5. **In a decode pipeline, the bottleneck is the work around the decoder.**
   NVDEC into GPU tensors is 5 to 6.6 times faster than software decode at
   1024 px. Copying through host memory takes 89 % of the round trip; an
   Nsight Systems trace showed why, and pinned, reused buffers made that path
   3.1 times faster. Turning the frame into a normalised tensor with the usual
   array steps takes six kernels; my fused CUDA kernel does it in one and makes
   decode-to-tensor 1.69 times faster, within 2 % of bare decoding. One
   stream already fills NVDEC, so more decode threads or processes add
   nothing. Moving the whole encode-decode loop of a camera onto the GPU, with
   two more CUDA kernels, makes it 5 times faster at 360 px and 21 times at
   1024 px.
6. **Training on coded frames helps only a little.** Fine-tuning on coded
   demonstrations wins back about 8 points at harsh QPs and costs nothing on
   clean frames.

![What the policy sees: untouched and QP 46 at 360 px, untouched and QP 34 at 96 px, with task success](docs/media/frames_policy_sees.png)

*The same first frame under the four B1 settings, cropped to the objects.
QP 46 at 360 px is blocky but keeps the objects' outlines. At 96 px they
blur, and QP 34 on top wipes out most of the labels.*

![Policy success against rate and PSNR, PushT and LIBERO](results/fig_overview_policies.png)

*Each point is one codec at one QP (500 episodes), as a share of untouched
success. LIBERO at 360 px stays flat; the same policy with a 96 px camera
falls like PushT, whose camera is 96 px too.*

![Nsight Systems trace: time per frame by stage on four decode paths, and a timeline of the round trip](results/fig_e0_trace.png)

*Time per decoded frame by stage. At 1024 px the round trip through host
memory spends most of its time in the two copies; pinned buffers cut them by
72 %.*

![Fused CUDA kernel: decode to a normalised tensor, and GPU kernels per frame](results/fig_k1_kernel.png)

*From NVDEC's output to a normalised float32 tensor: NVDEC's RGB conversion
plus five CuPy steps (six kernels, 0.12 ms of GPU time per frame at 1024 px)
against one fused kernel on the NV12 surface (0.011 ms). Its 8-bit output is
bit-exact with the CPU kernel.*

## What I tested

| Question | Experiments |
|---|---|
| Does a policy still work on coded frames? | PushT diffusion policy and SmolVLA on LIBERO, 500 episodes per setting (P1, P2) |
| Can PSNR or VMAF tell you when it breaks? | Kinetix physics sim with exact ground truth, about 70,000 clips (E1, E2) |
| Is it the policy or the frame size? | SmolVLA with a 96 px camera (P3) |
| What goes first in a small frame? | 4:2:0 against 4:4:4 (X3) |
| What does a real link do? | Delay, low-delay CBR, packet loss (P4) |
| Can training on coded frames fix it? | PushT fine-tuned on clean and on coded demonstrations (T1) |
| Does it hold on other tasks and seeds? | Three more LIBERO suites (B1), the headline settings on two more seed sets (S1) |
| Where does coding time go, and can I fix it? | Throughput, random access, Nsight Systems traces, a fused CUDA kernel, 1 to 8 streams, the coding loop on the GPU (E0, R2, N1, K1, N2, R1) |

47,340 policy episodes and about 89,000 coded clips, all on one RTX 5060 Ti.
Every prediction was written down in [HYPOTHESES.md](HYPOTHESES.md) before its
run, with the number that would prove it wrong; eight were wrong and are
reported as such.

## Recommended settings

| Situation | Setting |
|---|---|
| Streaming camera frames to a policy | Keep the full frame and raise the QP; never shrink to save bits |
| Small frames (around 100 px) | HEVC 4:4:4; 4:2:0 alone costs PushT 7 points |
| Lossy link | Keyframe every second; latency at or below 200 ms |
| Training loader, random access | Keyframe every 8 frames; NVDEC from 1024 px up |
| Loader that hands frames over on the host | Pinned buffers, allocated once; better, stay on the GPU |
| Decoded frames to model input | Ask NVDEC for NV12 and convert, lay out and normalise in one kernel |
| Many videos to decode | One stream fills NVDEC; parallelise the steps after decode instead |
| Coding camera frames in a control loop | Keep the loop on the GPU; set the keyframe QP yourself (FFmpeg's NVENC uses 0.8 times the QP) |
| Choosing a QP for a new policy | Measure closed-loop success; do not trust PSNR or VMAF |

## How it works

One command per experiment (`cil run <config>.yaml`). Frames are coded
through NVENC and NVDEC via PyNvVideoCodec and FFmpeg; every measurement goes
to a CSV with a manifest of GPU, driver and commit. Policies run through
LeRobot's own evaluation with a codec between the simulator and the policy.
Colour kernels of my own: C++ AVX2 on the CPU (about 4,400 megapixels per
second on one thread), and three in CUDA: NV12 to a normalised tensor in one
pass, and RGB to and from NV12 for a coding loop on the GPU. Each is tested
bit-exact against the CPU reference.

```bash
uv sync --extra sim --extra gpu
scripts/fetch_ffmpeg.sh && scripts/build_native.sh
uv run cil run configs/experiments/e1_rate_quality.yaml --tiny
uv run cil run configs/experiments/p1_policy_pusht.yaml --tiny
```

## More

- [docs/RESULTS.md](docs/RESULTS.md): one section per experiment, with
  tables, intervals and known problems.
- [docs/DETAILS.md](docs/DETAILS.md): all findings in full, the
  Kinetix/PushT/LIBERO comparison, lessons, every run command, next steps.
- [HYPOTHESES.md](HYPOTHESES.md): every prediction and its outcome.

Limits: one GPU, simulators only, most conditions run once.

MIT licence. NVIDIA SDK headers and sources are not part of this repository.
