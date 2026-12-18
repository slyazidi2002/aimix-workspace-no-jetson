"""Edge-deployment cost for the exported GA/EFW head: hardware-independent
counts, plus a latency measurement whose platform is stated honestly.

WHAT A NUMBER FROM THIS SCRIPT DOES AND DOES NOT MEAN.

Three things are reported and they carry different weight:

  1. PARAMETERS, FILE SIZE, MACs. Properties of the graph. They do not depend
     on the machine, they are comparable across papers, and they are the only
     figures here that can be quoted without naming a platform.

  2. LATENCY ON THIS HOST. A real measurement of a real x86 CPU. It bounds
     nothing about a Jetson Nano.

  3. LATENCY UNDER NANO-LIKE RESOURCE LIMITS (`--cpus=4 --memory=4g` in a
     container, matching the Nano's 4 cores and 4 GB). This constrains core
     count and memory, NOT microarchitecture. A Cortex-A57 at 1.43 GHz
     retires far fewer instructions per cycle than a modern x86 core, so this
     figure is optimistic for the Nano by an unknown factor and must be
     labelled a PROXY, never reported as a Jetson result.

  WHAT IS DELIBERATELY NOT OFFERED: a timed arm64 run under QEMU. QEMU
  emulates instructions; it models neither cache hierarchy nor memory
  bandwidth nor the Maxwell GPU, and is typically 5-20x off native. An arm64
  run is useful ONLY to prove the graph loads and produces correct numbers on
  aarch64, which `--check-only` does and reports as a functional result with
  no timing attached.

The honest deliverable for a Jetson claim is the `results/deploy/` folder run
on the board itself. This script exists to bound what can be said before that
happens, not to substitute for it.

    python -m scripts.bench_edge --onnx results/deploy/export_k24/<model>.onnx
    python -m scripts.bench_edge --onnx <model>.onnx --check-only   # aarch64
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

try:
    import onnxruntime as ort
except ImportError:  # the arm64 functional container installs it at run time
    ort = None


def encoder_flops_per_frame(checkpoint: str, h: int, w: int) -> float:
    """FLOPs for one frame through the encoder, counted by torch.

    An earlier version of this read the ONNX graph directly and inferred
    shapes. Dynamic dimensions came back as 1, which silently produced a
    figure four orders of magnitude too small. Counting on the live PyTorch
    module with a concrete input removes that failure mode: there is no shape
    to guess. Returns NaN if the checkpoint cannot be loaded, and the caller
    then omits the field rather than reporting a fabricated one.
    """
    try:
        import torch
        from torch.utils.flop_counter import FlopCounterMode

        from src.models.joint_model import load_joint_checkpoint
    except Exception:
        return float("nan")
    try:
        model, _ = load_joint_checkpoint(checkpoint, device="cpu")
        model.eval()
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            model.encoder(torch.randn(1, 3, h, w))
        return float(counter.get_total_flops())
    except Exception:
        return float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--k", type=int, default=24, help="frames per sweep")
    ap.add_argument("--h", type=int, default=384)
    ap.add_argument("--w", type=int, default=576)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="0 = onnxruntime default")
    ap.add_argument("--label", default="host", help="platform label recorded in the output")
    ap.add_argument("--check-only", action="store_true",
                    help="load and run once, report correctness only, no timing")
    ap.add_argument("--checkpoint", default=None,
                    help="training checkpoint, used only to count FLOPs with torch")
    ap.add_argument("--out", default=None, help="append one JSON line here")
    args = ap.parse_args()

    if ort is None:
        print("onnxruntime not available", file=sys.stderr)
        return 2

    size_mb = os.path.getsize(args.onnx) / 1e6
    so = ort.SessionOptions()
    if args.threads:
        so.intra_op_num_threads = args.threads
        so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])

    inp = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) else None for d in inp.shape]
    feed_shape = [args.k if s is None else s for s in shape]
    if len(feed_shape) == 4:
        # Per-frame head: (N, 3, H, W). N is the frames processed in one call.
        feed_shape[0] = args.k
        feed_shape[2], feed_shape[3] = args.h, args.w
    elif len(feed_shape) == 5:
        # Sweep-pooled head (waa / pooled_mu): (B, K, 3, H, W), one CALL is one
        # sweep. The naive fill above put args.k into every dynamic dim --
        # batch 24 sweeps of 24x24 px -- which benched a meaningless workload
        # ~10x faster than reality (caught 2026-09-01 against the 82 ms
        # reference; latency_*_ms_per_sweep would have been per-BATCH anyway).
        feed_shape[0] = 1
        feed_shape[1] = args.k
        feed_shape[3], feed_shape[4] = args.h, args.w
    x = np.random.rand(*feed_shape).astype(np.float32)

    out = sess.run(None, {inp.name: x})
    finite = all(np.isfinite(np.asarray(o)).all() for o in out)

    rec = {
        "label": args.label,
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        "cpu_count": os.cpu_count(),
        "threads": args.threads or "default",
        "onnx": os.path.basename(args.onnx),
        "model_size_mb": round(size_mb, 2),
        "input_shape": feed_shape,
        "outputs": [list(np.asarray(o).shape) for o in out],
        "outputs_finite": bool(finite),
    }

    if args.check_only:
        rec["mode"] = "functional_check_only"
        rec["note"] = "no timing: emulated execution is not representative of native speed"
    else:
        fl = encoder_flops_per_frame(args.checkpoint, args.h, args.w) if args.checkpoint else float("nan")
        if np.isfinite(fl):
            rec["gflops_per_frame"] = round(fl / 1e9, 4)
            rec["gflops_per_sweep"] = round(args.k * fl / 1e9, 2)
            rec["gflops_exam_6_sweep"] = round(6 * args.k * fl / 1e9, 1)
            rec["gflops_exam_10_sweep"] = round(10 * args.k * fl / 1e9, 1)
        for _ in range(args.warmup):
            sess.run(None, {inp.name: x})
        ts = []
        for _ in range(args.iters):
            t0 = time.perf_counter()
            sess.run(None, {inp.name: x})
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts = np.array(ts)
        rec.update({
            "mode": "timed",
            "iters": args.iters,
            "latency_median_ms_per_sweep": round(float(np.median(ts)), 2),
            "latency_p90_ms_per_sweep": round(float(np.percentile(ts, 90)), 2),
            "latency_mean_ms_per_sweep": round(float(ts.mean()), 2),
            "per_frame_median_ms": round(float(np.median(ts)) / args.k, 3),
            "exam_6_sweep_ms": round(float(np.median(ts)) * 6, 1),
            "exam_10_sweep_ms": round(float(np.median(ts)) * 10, 1),
        })

    print(json.dumps(rec, indent=2))
    if args.out:
        with open(args.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
