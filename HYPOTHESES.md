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

## Results log

| ID | Status | Date | Commit | Note |
|----|--------|------|--------|------|
| H0 | open | | | |
| H1 | open | | | |
| H2 | open | | | |
| H3 | open | | | |
| H4 | open | | | |
| H5 | open | | | |
| R2a | open | | | |
| R2b | open | | | |
| R2c | open | | | |
| R2d | open | | | |
