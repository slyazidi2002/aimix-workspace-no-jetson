"""
src/deploy/benchmark.py

Per `coding_requirements.md` §9: measure params (`sum(p.numel())`), FLOPs
(`thop`/`fvcore`), latency for **fast vs thorough** mode broken down by stage
(detector / embedding / K-means / model), benchmarking **both K-means
backends** (sklearn-CPU vs numpy/torch). Real measurements only -- no
fabricated device numbers.

Design principle (Tanya, this session): this module is the MEASUREMENT LOGIC.
Every number it reports is really measured on whatever model/inputs it's
handed. Run now with a randomly-initialized dummy model + synthetic frames and
it produces real timings/params/FLOPs *for that dummy* (useful for validating
the harness); hand it the final trained+exported model on the target device
and the identical code produces the real deployment numbers. Nothing here
hard-codes or fabricates a device measurement -- the on-device timings can
ONLY come from actually running `ondevice_runner.py` (below) on the phone /
Jetson.

Stage breakdown maps to the pipeline:
    detector   -- frozen Faster R-CNN over all frames (selection/embeddings.py)
    embedding  -- GAP of the detector backbone feature map -> 256-d per frame
    kmeans     -- confidence-weighted K-means frame selection (both backends)
    model      -- the trainable encoder+heads over the K representative frames
Fast mode: n_restarts=1 (kmeans runs once). Thorough mode: n_restarts=N
(kmeans runs N times for the within-sweep variance) -- so the kmeans stage is
the one that actually differs between modes; everything else is identical, and
the harness measures that rather than assuming it.

FLOPs backend: tries `thop` then `fvcore`; if neither is installed, params are
still reported and FLOPs come back None (not a fabricated estimate). CPU
latency uses a proper warmup + repeated-trial median (not a single timed run,
which is dominated by one-off allocation/caching noise).

Run the synthetic smoke test:  ``python -m src.deploy.benchmark``
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Static model cost: params + FLOPs                                             #
# --------------------------------------------------------------------------- #
def count_params(model: nn.Module) -> Dict[str, int]:
    """Total and trainable parameter counts -- always available (pure torch)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}


def model_size_mb(model: nn.Module) -> float:
    """On-disk-ish size estimate from parameter + buffer byte counts (real
    arithmetic on real tensors, not a guess)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_bytes + buffer_bytes) / (1024 ** 2)


def count_flops(model: nn.Module, example_input: torch.Tensor) -> Optional[float]:
    """FLOPs for one forward pass via thop, then fvcore. Returns None (NOT a
    fabricated number) if neither profiler is installed -- the caller reports
    'unavailable' rather than inventing a figure."""
    try:
        from thop import profile   # lazy, deploy-only
        macs, _ = profile(model, inputs=(example_input,), verbose=False)
        return float(macs) * 2.0   # MACs -> FLOPs
    except ImportError:
        pass
    except Exception:  # noqa: BLE001 -- thop ran but failed on this graph/input; fall through / report None
        return None
    try:
        from fvcore.nn import FlopCountAnalysis   # lazy, deploy-only
        return float(FlopCountAnalysis(model, example_input).total()) * 2.0
    except ImportError:
        return None
    except Exception:  # noqa: BLE001 -- profiler failed on this graph; report unavailable, don't fabricate
        return None


# --------------------------------------------------------------------------- #
# Latency: warmup + repeated-trial median                                       #
# --------------------------------------------------------------------------- #
@dataclass
class LatencyStat:
    median_ms: float
    mean_ms: float
    std_ms: float
    p90_ms: float
    n_trials: int

    @classmethod
    def from_samples(cls, samples_ms: List[float]) -> "LatencyStat":
        arr = np.asarray(samples_ms, dtype=np.float64)
        return cls(
            median_ms=float(np.median(arr)), mean_ms=float(arr.mean()),
            std_ms=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            p90_ms=float(np.percentile(arr, 90)), n_trials=len(arr),
        )


def time_callable(fn: Callable[[], None], n_warmup: int = 3, n_trials: int = 20) -> LatencyStat:
    """Median wall-clock latency of `fn` over `n_trials`, after `n_warmup`
    untimed runs (warmup absorbs lazy init / allocator / cache effects that
    would otherwise dominate a single timed call). Synchronizes CUDA if the
    work touches the GPU so the timing captures actual compute, not just
    kernel-launch return."""
    for _ in range(n_warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    samples = []
    for _ in range(n_trials):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return LatencyStat.from_samples(samples)


# --------------------------------------------------------------------------- #
# Per-stage pipeline benchmark                                                  #
# --------------------------------------------------------------------------- #
@dataclass
class StageBenchmark:
    """One stage's timing plus how many times it runs per sweep in this mode
    (kmeans runs n_restarts times in thorough mode; everything else once)."""
    stage: str
    latency: LatencyStat
    runs_per_sweep: int = 1

    @property
    def total_ms_per_sweep(self) -> float:
        return self.latency.median_ms * self.runs_per_sweep


@dataclass
class PipelineBenchmark:
    mode: str                        # "fast" | "thorough"
    n_restarts: int
    kmeans_backend: str
    stages: List[StageBenchmark] = field(default_factory=list)
    total_params: Optional[int] = None
    model_flops: Optional[float] = None
    model_size_mb: Optional[float] = None

    @property
    def total_ms_per_sweep(self) -> float:
        return sum(s.total_ms_per_sweep for s in self.stages)

    def as_row(self) -> Dict:
        row = {
            "mode": self.mode, "n_restarts": self.n_restarts, "kmeans_backend": self.kmeans_backend,
            "total_ms_per_sweep": round(self.total_ms_per_sweep, 3),
            "total_params": self.total_params,
            "model_flops": self.model_flops,
            "model_size_mb": round(self.model_size_mb, 3) if self.model_size_mb is not None else None,
        }
        for s in self.stages:
            row[f"{s.stage}_ms"] = round(s.total_ms_per_sweep, 3)
        return row


def benchmark_pipeline(
    stage_fns: Dict[str, Callable[[], None]],
    mode: str,
    n_restarts: int,
    kmeans_backend: str,
    model: Optional[nn.Module] = None,
    model_example_input: Optional[torch.Tensor] = None,
    n_warmup: int = 3,
    n_trials: int = 20,
) -> PipelineBenchmark:
    """Time each stage in `stage_fns` (keys are stage names; a 'kmeans' key is
    given `runs_per_sweep = n_restarts`, all others 1) and attach static model
    cost if `model` is provided. Every timing is really measured on the
    callables handed in -- swap the dummy callables for real
    detector/embedding/kmeans/model calls on-device and the same code yields
    real numbers."""
    stages = []
    for name, fn in stage_fns.items():
        runs = n_restarts if name == "kmeans" else 1
        stages.append(StageBenchmark(stage=name, latency=time_callable(fn, n_warmup, n_trials), runs_per_sweep=runs))

    bench = PipelineBenchmark(mode=mode, n_restarts=n_restarts, kmeans_backend=kmeans_backend, stages=stages)
    if model is not None:
        counts = count_params(model)
        bench.total_params = counts["total_params"]
        bench.model_size_mb = model_size_mb(model)
        if model_example_input is not None:
            bench.model_flops = count_flops(model, model_example_input)
    return bench


def benchmark_kmeans_backends(
    embeddings: np.ndarray, weights: np.ndarray, k: int = 16,
    n_warmup: int = 2, n_trials: int = 10,
) -> Dict[str, LatencyStat]:
    """Time BOTH K-means backends (sklearn-CPU vs numpy_torch) on the same real
    embeddings, so §9's 'benchmark both, keep the fastest at equal selection
    quality' is a measured comparison. Uses the real `selection.weighted_kmeans.select`."""
    from src.selection.weighted_kmeans import select

    results = {}
    for backend in ("sklearn", "numpy_torch"):
        results[backend] = time_callable(
            lambda b=backend: select(embeddings, weights, k=k, n_restarts=1, seed=0, backend=b),
            n_warmup=n_warmup, n_trials=n_trials,
        )
    return results


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import pandas as pd

    from src.models.aggregation import AggregationConfig
    from src.models.encoders import build_encoder
    from src.models.joint_model import JointModel, TargetStats

    torch.manual_seed(0)
    np.random.seed(0)

    # --- 1. params / size / FLOPs on a real dummy model (real numbers for the dummy).
    #        params/size use the FULL model; FLOPs are measured on the exportable per-frame
    #        net (PerFrameHead) -- that's the [B,3,H,W] graph that actually runs on-device,
    #        and profiling the full JointModel would need its [B,K,3,H,W] sweep input. ---
    from src.deploy.export import PerFrameHead
    model = JointModel(build_encoder("mobilenetv3-small", pretrained=False),
                       TargetStats(196, 28, 1800, 700), AggregationConfig()).eval()
    counts = count_params(model)
    size = model_size_mb(model)
    assert counts["total_params"] > 0 and counts["trainable_params"] > 0
    assert size > 0
    perframe = PerFrameHead(model).eval()
    flops = count_flops(perframe, torch.rand(1, 3, 128, 96))   # None if no profiler installed -- not fabricated
    assert flops is None or flops > 0
    print(f"[1/5] static cost OK: {counts['total_params']:,} params, {size:.2f} MB, "
          f"per-frame FLOPs={'unavailable (no thop/fvcore)' if flops is None else f'{flops/1e9:.3f} GFLOPs'}")

    # --- 2. time_callable: warmup + trials, median is a real positive measurement ---
    def busy():
        _ = sum(i * i for i in range(5000))
    stat = time_callable(busy, n_warmup=2, n_trials=15)
    assert stat.median_ms > 0 and stat.n_trials == 15 and stat.p90_ms >= stat.median_ms
    print(f"[2/5] time_callable OK: median={stat.median_ms:.4f}ms p90={stat.p90_ms:.4f}ms over {stat.n_trials} trials")

    # --- 3. fast vs thorough: kmeans stage scales with n_restarts, other stages don't ---
    def fake_detector(): _ = np.random.rand(200, 200).sum()
    def fake_embedding(): _ = np.random.rand(64, 960).sum()
    def fake_kmeans(): _ = np.random.rand(64, 960); _ = _.mean(axis=0)
    def fake_model():
        with torch.no_grad():
            _ = model.encoder(torch.rand(16, 3, 96, 72))
    stage_fns = {"detector": fake_detector, "embedding": fake_embedding, "kmeans": fake_kmeans, "model": fake_model}

    fast = benchmark_pipeline(stage_fns, "fast", n_restarts=1, kmeans_backend="sklearn",
                              model=perframe, model_example_input=torch.rand(1, 3, 96, 72), n_trials=8)
    thorough = benchmark_pipeline(stage_fns, "thorough", n_restarts=10, kmeans_backend="sklearn",
                                  model=perframe, model_example_input=torch.rand(1, 3, 96, 72), n_trials=8)
    fast_kmeans = next(s for s in fast.stages if s.stage == "kmeans")
    thor_kmeans = next(s for s in thorough.stages if s.stage == "kmeans")
    assert thor_kmeans.runs_per_sweep == 10 and fast_kmeans.runs_per_sweep == 1
    assert thor_kmeans.total_ms_per_sweep > fast_kmeans.total_ms_per_sweep, \
        "thorough kmeans (10 restarts) must cost more per sweep than fast (1 restart)"
    # non-kmeans stages run once in both modes
    fast_model = next(s for s in fast.stages if s.stage == "model")
    thor_model = next(s for s in thorough.stages if s.stage == "model")
    assert fast_model.runs_per_sweep == thor_model.runs_per_sweep == 1
    print(f"[3/5] fast vs thorough OK: kmeans runs_per_sweep 1->10; "
          f"total/sweep fast={fast.total_ms_per_sweep:.3f}ms < thorough={thorough.total_ms_per_sweep:.3f}ms "
          f"(only the kmeans stage scaled)")

    # --- 4. both K-means backends timed on the same real embeddings, real select() calls ---
    emb = np.random.rand(80, 960).astype(np.float32)
    w = np.random.rand(80).astype(np.float32)
    backend_stats = benchmark_kmeans_backends(emb, w, k=16, n_trials=5)
    assert set(backend_stats) == {"sklearn", "numpy_torch"}
    assert all(s.median_ms > 0 for s in backend_stats.values())
    print(f"[4/5] K-means backend comparison OK (real select() calls): "
          f"sklearn={backend_stats['sklearn'].median_ms:.3f}ms  "
          f"numpy_torch={backend_stats['numpy_torch'].median_ms:.3f}ms")

    # --- 5. as_row -> a clean flat table row (what gets written to a results CSV) ---
    df = pd.DataFrame([fast.as_row(), thorough.as_row()])
    assert set(["mode", "n_restarts", "kmeans_backend", "total_ms_per_sweep", "total_params",
                "detector_ms", "embedding_ms", "kmeans_ms", "model_ms"]).issubset(df.columns)
    assert list(df["mode"]) == ["fast", "thorough"]
    print(f"[5/5] as_row OK: flat table with per-stage columns, ready for a results CSV\n{df[['mode','n_restarts','kmeans_ms','total_ms_per_sweep','total_params']].to_string(index=False)}")

    print("\n[smoke] benchmark.py OK")


# --------------------------------------------------------------------------- #
# CLI: benchmark a REAL trained checkpoint (vs. the smoke test's dummy model)    #
# --------------------------------------------------------------------------- #
def _cli() -> None:
    import argparse

    import pandas as pd

    from src.deploy.export import PerFrameHead, WAASweepHead
    from src.models.joint_model import load_joint_checkpoint

    ap = argparse.ArgumentParser(description="Benchmark params/FLOPs/size/latency of a trained JointModel checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--h", type=int, default=256)
    ap.add_argument("--w", type=int, default=192)
    ap.add_argument("--k", type=int, default=16, help="K frames per sweep (only used for a WAA checkpoint)")
    ap.add_argument("--n-trials", type=int, default=20)
    ap.add_argument("--out", default=None, help="optional CSV path to write the result row")
    args = ap.parse_args()

    device = torch.device(args.device)
    model, _target_stats = load_joint_checkpoint(args.checkpoint, device)
    model.eval()
    is_waa = model.aggregation_cfg.use_waa
    if is_waa:
        net = WAASweepHead(model).eval()
        example = torch.rand(1, args.k, 3, args.h, args.w, device=device)
    else:
        net = PerFrameHead(model).eval()
        example = torch.rand(1, 3, args.h, args.w, device=device)

    counts = count_params(model)
    size_mb = model_size_mb(model)
    flops = count_flops(net, example)

    def _fwd():
        with torch.no_grad():
            net(example)

    latency = time_callable(_fwd, n_warmup=5, n_trials=args.n_trials)

    print(f"[benchmark] checkpoint={args.checkpoint}  device={device}")
    print(f"  total_params={counts['total_params']:,}  trainable_params={counts['trainable_params']:,}")
    print(f"  model_size_mb={size_mb:.2f}")
    print(f"  FLOPs={'unavailable (no thop/fvcore)' if flops is None else f'{flops / 1e9:.3f} GFLOPs'}")
    if is_waa:
        print(f"  per-sweep (WAA, all K={args.k} frames pooled in one forward) latency: "
              f"median={latency.median_ms:.3f}ms  p90={latency.p90_ms:.3f}ms  ({args.n_trials} trials, warm)")
    else:
        print(f"  per-frame forward latency: median={latency.median_ms:.3f}ms  p90={latency.p90_ms:.3f}ms  "
              f"({args.n_trials} trials, warm)")
    print("  NOTE: MODEL-ONLY latency (single synthetic sweep, no detector/embedding/kmeans) -- "
          "full pipeline latency (detector+embedding+kmeans+model, real sweep data) needs "
          "benchmark_pipeline()/benchmark_kmeans_backends() wired to a real sweep, not this CLI.")

    if args.out:
        row = {
            "checkpoint": args.checkpoint, "device": str(device),
            "total_params": counts["total_params"], "trainable_params": counts["trainable_params"],
            "model_size_mb": size_mb, "flops": flops,
            "latency_median_ms": latency.median_ms, "latency_p90_ms": latency.p90_ms,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        pd.DataFrame([row]).to_csv(args.out, index=False)
        print(f"  wrote -> {args.out}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        _smoke_test()
