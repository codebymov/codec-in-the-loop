# Plan after v0.1

Written 2026-12-12. This is a plan, not a result. The literature notes come from
one web research pass and have not all been re-read; re-check any number against
its source before citing it.

## What the project is for

Measure what hardware video coding does to simulator frames used for machine
learning, and turn that into settings and decode paths a data pipeline can use.
v0.1 (E0, E1, E2 and the constant-QP condition) did this on one 2D simulator.
The next steps have to show two things v0.1 does not:

1. an engineering result with a before and an after (R2, then R1);
2. that the method says something about a task people care about (a second
   workload with a policy in the loop).

## Order of work

| Step | What | Why it comes here |
|------|------|-------------------|
| 1 | R2: keyframe interval against random-access decode | Stays inside this repository; gives the first before/after figure; directly comparable with published loader numbers |
| 2 | Second workload, stage A: PushT through LeRobot | About an hour of setup; has a lossless image dataset, keypoint ground truth and a public policy with a published success rate |
| 3 | Second workload, stage B: LIBERO through LeRobot | 3D-rendered, a standard robot-learning benchmark; the convincing version of stage A |
| 4 | E0 multi-stream in one process, with one profiler trace | Removes the known flaw in the stream axis of E0 |
| 5 | R1: GPU-only write path | Needs the encoder start-up and zero-copy checks from the roadmap |
| later | R3 (upstream report), E3, E4, R4 | Unchanged from the roadmap |

Steps 1 to 3 carry most of the weight for showing that the work is useful.

## Second workload

**Chosen: robot manipulation through LeRobot, in two stages.**

- **Stage A, PushT.** `lerobot/pusht_image` is an image-stored reference,
  `lerobot/pusht_keypoints` holds the T-block keypoints, and
  `lerobot/diffusion_pusht` is a public policy with a published 65.4 % success
  rate over 500 episodes. The frames are 96 px and flat-coloured, so this stage
  proves the harness more than it proves transfer.
- **Stage B, LIBERO.** 256 px 3D-rendered frames from two cameras, with both a
  PNG and an AV1 dataset on the Hub and public policies (`smolvla_libero`;
  `pi05_libero_finetuned` at 97.5 % if it fits in 16 GB). MuJoCo renders through
  EGL on the existing driver, so no root is needed.
- **Experiment in both stages:** put NVENC and NVDEC between the simulator and
  the frozen policy, sweep codec and QP, and report task success against
  measured bits per pixel, next to PSNR and VMAF. This is the question E2 could
  only approximate with pixel positions: does the policy's behaviour change?
- **Fallback:** ALOHA transfer-cube with the public ACT policy (83.0 %,
  480 x 640) if LIBERO does not install.

**Rule change this needs.** The project rule "use only the public Kinetix
repository" was written for v0.1. The second workload uses the public LeRobot
package, its public datasets and public checkpoints, and nothing else. Kinetix
results stay as they are.

**Not chosen, and why**

- **Solaris** (Minecraft world-model data engine). Its recording path is a good
  example of what R1 targets: screen capture, `h264_nvenc` at preset P5 and
  constant quality 20, no B-frames, then a second encode in post-processing and
  CPU decode with `decord` in the loader. It needs Docker and the NVIDIA
  container toolkit, has no lossless capture and no object state. Use it as a
  cited example, and as an R3 candidate if Docker becomes available.
- **Open X-Embodiment, DROID, BridgeData.** Real footage: no lossless reference
  and no ground-truth state. Usable only as a decode-throughput corpus.
- **ManiSkill3, Isaac Lab, Madrona MJX.** Setup needs system packages or more
  memory than this machine has, and no public policies for the core tasks were
  found.

## External numbers to measure against

| Our measurement | Published comparison | What agreement would look like |
|-----------------|----------------------|--------------------------------|
| E0: hardware decode wins at 1024 px, loses at 256 px with several streams | TorchCodec: CUDA 320 against CPU 155 frames/s sequential at 1080p; CUDA 110 against CPU 618 at 540p | The same sign flip with frame size. Already consistent |
| R2: slowdown from short to long keyframe interval, hardware seek | PyNvVideoCodec note: random 30-frame sampling at 78.4 frames/s (GOP 30) against 37.3 (GOP 250), 1080p | A ratio near 2 for clip sampling between intervals 30 and 250 |
| R2: hardware against software seek at long intervals | TorchCodec at GOP 600: 10 random frames at 16.8 frames/s on CPU against 9.4 on CUDA | Hardware seek losing its advantage as the interval grows |
| R2: storage against load time at short intervals | LeRobot default (AV1, interval 2, CRF 30); arXiv 2610.33079: interval 8 to 32 cuts load time 14.8 % for 4.7 % more payload (CPU only) | Our interval-2 row is the LeRobot layout; none of the published numbers use hardware seek |
| H2: B-frames do not help | D2E: fixing GOP 30 with no B-frames doubles loader throughput; Solaris and LeRobot both record without B-frames | Consistent; ours adds the rate side |
| E2: little task damage at sane settings | Robo-DM: AV1 CRF 30 costs +2.6 % validation loss on Octo; Otani et al.: no accuracy loss below CRF 20, about 5 % at CRF 40 | The stage A and B success-rate curves should be flat until harsh settings |

The published numbers were measured on other hardware (data-centre GPUs, other
CPUs, other content), so only ratios and trends are comparable, never absolute
frame rates.

**A gap this project can fill:** the research pass found no study that sweeps a
hardware codec against robot-policy success. SPARC (arXiv 2606.16253) uses the
same codec-in-the-loop protocol but compares against JPEG only.

## Sources, in one or two sentences each

- **LeRobot video benchmark** (`benchmarks/video/README.md`, tag v0.4.0).
  Software-codec sweep over four image datasets; chose AV1, keyframe interval 2,
  CRF 30 for random-access load time. No policy metric. The closest prior
  benchmark.
- **LeRobot dataset v3 docs.** Many episodes per MP4 shard, state and actions
  in Parquet; hardware encoders are mapped to constant QP. Defines the layout R2
  should include.
- **TorchCodec decoder benchmarks** (`benchmark_readme_data.json`). CPU, CUDA
  and older decoders on sequential, random and loader-style reads. Independent
  evidence that hardware decode loses at small frames and on sparse seeks.
- **PyNvVideoCodec application note.** Sequential against sampled decode at GOP
  30 and 250 on a data-centre GPU. The only vendor numbers for seek cost.
- **Rethinking Video Storage for AI Training** (arXiv 2610.33079). Measures
  frames decoded but discarded under random access and proposes a layout that
  beats LeRobot v3, on CPU only. The most direct comparison for R2.
- **D2E** (arXiv 2510.05684). Fixed GOP 30 without B-frames plus batched decode
  gives about ten times the loader throughput on desktop recordings.
- **Robo-DM** (ICRA 2025). AV1 CRF 30 is up to 70 times smaller than RLDS and
  costs 2.6 % validation loss on a robot policy. The one training-side number.
- **SPARC** (arXiv 2606.16253). Task-aware compression for robot policies,
  success rate against bpp with the codec between simulator and policy. Same
  protocol as stages A and B, without standard video codecs.
- **Otani et al.** (arXiv 2204.09166) and **Poyser et al.** (arXiv 2007.14314).
  Action recognition is robust to compression up to about CRF 30 and collapses
  near CRF 40.
- **Solaris** (arXiv 2602.22208) and its engine. A published world-model
  pipeline that records with NVENC; read in full for its recording settings.
- **NVVL blog** (NVIDIA, 2018). Source of the rule of thumb that the keyframe
  interval should match the clip length, which R2b tests.

## Open items

- Nsight Systems is not installed and installing it needs root; the profiler
  trace each track requires has no tool yet.
- Hypothesis statuses in `HYPOTHESES.md` were set on 2026-12-16 (P2 on the same day, after the LIBERO sweep).
- The contact-timing metric should be replaced or dropped before it carries a
  claim.
- The H.264 thin-edge error and the B-frame result are side checks on a few
  clips; neither is in `results/`.
