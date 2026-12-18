"""Decode N HEVC streams at once, as N threads in one process or N processes (N2).

Each worker decodes its own E0 stream with NVDEC to NV12 in device memory (no colour
conversion, so the decoder itself is measured), wraps each frame as a CuPy array, and
waits at a barrier after its warm-up so that all workers start together. While they
run, nvidia-smi samples the decoder's utilisation every 100 ms.

Prints one JSON line: aggregate and per-stream frames per second, mean decoder
utilisation over the measured window. Run under nsys for a timeline
(scripts/trace_streams.sh); every Decode call is an NVTX range named after its stream.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def worker(i: int, args, barrier, results) -> None:
    import cupy as cp
    import PyNvVideoCodec as nvc
    from cupy.cuda import nvtx

    path = ROOT / f"cache/e0/{args.codec}_{args.size}_stream{i}.hevc"
    demuxer = nvc.CreateDemuxer(filename=str(path))
    decoder = nvc.CreateDecoder(gpuid=0, codec=demuxer.GetNvCodecId(), usedevicememory=True,
                                outputColorType=nvc.OutputColorType.NATIVE)
    packets = iter(demuxer)
    n, start = 0, None
    total = args.warmup + args.frames
    while n < total:
        if n >= args.warmup and start is None:
            cp.cuda.Device().synchronize()
            barrier.wait()
            start = time.perf_counter()
        nvtx.RangePush(f"decode_s{i}" if start else f"warmup_s{i}")
        frames = decoder.Decode(next(packets))
        nvtx.RangePop()
        for frame in frames:
            cp.from_dlpack(frame)
            n += 1
    cp.cuda.Device().synchronize()
    end = time.perf_counter()
    results.append({"stream": i, "start": start, "end": end, "frames": n - args.warmup})


def _proc(i, args, barrier, queue):
    out = []
    worker(i, args, barrier, out)
    queue.put(out[0])


def sample_decoder(stop: threading.Event, samples: list) -> None:
    cmd = ["nvidia-smi", "--query-gpu=utilization.decoder", "--format=csv,noheader,nounits",
           "-lms", "100"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
    for line in proc.stdout:
        samples.append((time.perf_counter(), float(line.strip())))
        if stop.is_set():
            break
    proc.terminate()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--mode", choices=["threads", "processes"], default="threads")
    ap.add_argument("--codec", default="hevc")
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--frames", type=int, default=1500, help="per stream, after warm-up")
    ap.add_argument("--warmup", type=int, default=64)
    args = ap.parse_args()

    stop, samples = threading.Event(), []
    sampler = threading.Thread(target=sample_decoder, args=(stop, samples), daemon=True)
    sampler.start()
    if args.mode == "threads":
        barrier, results = threading.Barrier(args.streams), []
        threads = [threading.Thread(target=worker, args=(i, args, barrier, results))
                   for i in range(args.streams)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    else:
        ctx = mp.get_context("spawn")
        barrier, queue = ctx.Barrier(args.streams), ctx.Queue()
        procs = [ctx.Process(target=_proc, args=(i, args, barrier, queue))
                 for i in range(args.streams)]
        for p in procs:
            p.start()
        results = [queue.get() for _ in procs]
        for p in procs:
            p.join()
    stop.set()
    # perf_counter is CLOCK_MONOTONIC on Linux, so times compare across processes
    t0 = min(r["start"] for r in results)
    t1 = max(r["end"] for r in results)
    frames = sum(r["frames"] for r in results)
    window = [u for t, u in samples if t0 <= t <= t1]
    print(json.dumps({
        "codec": args.codec, "size": args.size, "mode": args.mode, "streams": args.streams,
        "frames": frames, "seconds": t1 - t0, "fps": frames / (t1 - t0),
        "fps_per_stream": [r["frames"] / (r["end"] - r["start"]) for r in
                           sorted(results, key=lambda r: r["stream"])],
        "decoder_util_mean": sum(window) / len(window) if window else None,
        "decoder_util_samples": len(window),
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
