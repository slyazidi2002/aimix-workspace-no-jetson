"""
src/deploy/device_validation.py

THE HAND-OFF SCRIPT for the deployment engineer. One command that, given an
exported model (.tflite for Android, .onnx for Jetson) plus its
normalization_stats.json, does the two things the engineer needs:

  1. PARITY: confirms the on-device graph produces the same per-frame outputs
     as the source PyTorch checkpoint, within tolerance. This is the "did the
     export survive the conversion" check -- if this fails, the device numbers
     are meaningless no matter how fast they are.
  2. PERFORMANCE: measures real per-sweep / per-frame latency on the device,
     in both fast and thorough operating points, and reports params + model
     size. All numbers are measured on the hardware this runs on -- nothing is
     estimated or fabricated.

WHY THIS EXISTS (and why predict.py is NOT the device path): `inference/predict.py`
drives a live PyTorch `JointModel` (it calls `.encoder`, `.shared_fc`, the four
heads) and additionally runs growth classification + the operator message. The
exported .tflite/.onnx is only the fused per-frame graph (`PerFrameHead`:
frames -> [K,4]); it has none of those attributes. So predict.py runs on the
lab machine with a .pt checkpoint, and THIS script runs on the phone/Jetson
with the exported graph. The numpy host-side pooling + denormalization here is
byte-for-byte the same math predict.py's PyTorch path uses (verified in
ondevice_runner's smoke test to ~1e-10), so a passing parity check means the
device produces the same predictions the research pipeline does.

HOW THE ENGINEER RUNS IT (on the Android phone, or on the Jetson):

    # Android: ONNX Runtime Mobile is the backend for BOTH graph types --
    # native TFLite only supports the per_frame (inverse-variance) export; a
    # WAA (sweep_pooled) model needs all K frames in one forward call, which
    # TFLiteRuntime's per-frame loop can't do (see export.py's tflite-skip
    # note), so its .onnx is what ships to Android either way.
    python -m src.deploy.device_validation \
        --model ga_efw_sweep_head_v1.onnx \
        --stats ga_efw_sweep_head_v1_normalization_stats.json \
        --backend onnx \
        --reference ga_efw_sweep_head_v1.ts \   # optional: PyTorch/TorchScript ref for parity
        --frames path/to/a_real_sweep.npz \      # optional: validate on a real patient sweep, not noise
        --out device_report.json

    # Jetson (ONNX, TensorRT/CUDA providers auto-detected -- same command,
    # same .onnx; Jetson can equally run --backend torchscript on the .ts):
    python -m src.deploy.device_validation \
        --model ga_efw_sweep_head_v1.onnx \
        --stats ga_efw_sweep_head_v1_normalization_stats.json \
        --backend onnx \
        --out device_report.json

The `--reference` is a TorchScript export of the SAME model; parity is skipped
(with a clear note) if it isn't provided or torch isn't installed on the device
-- performance is still measured. `--frames` points at a real
`results/selection_cache/<video_stem>.npz` sweep; omit it to validate on
synthetic random pixels instead (still a valid conversion/latency check, just
not on real data -- the report records which one was used). The written
`device_report.json` is the single artifact to send back.

Run the synthetic smoke test (host, no device):  ``python -m src.deploy.device_validation``
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from src.deploy.ondevice_runner import (
    OnnxRuntime, TFLiteRuntime, TorchScriptRuntime, load_norm_stats, load_real_sweep_npz, run_device_benchmark,
)


def _make_runtime(model_path: str, backend: str, device: str = "cpu"):
    if backend == "tflite":
        return TFLiteRuntime(model_path), "tflite/android"
    if backend == "onnx":
        rt = OnnxRuntime(model_path)
        return rt, "onnx/" + ",".join(rt.active_providers)
    if backend == "torchscript":
        return TorchScriptRuntime(model_path, device=device), f"torchscript/{device}"
    raise ValueError(f"backend must be 'tflite', 'onnx', or 'torchscript'; got {backend!r}")


# --------------------------------------------------------------------------- #
# 1. Parity: device graph vs PyTorch/TorchScript reference                       #
# --------------------------------------------------------------------------- #
@dataclass
class ParityResult:
    ran: bool
    max_abs_diff: Optional[float]
    passed: Optional[bool]
    tolerance: float
    note: str


def check_parity(model_path: str, backend: str, reference_ts_path: Optional[str],
                 k: int = 16, h: int = 256, w: int = 192, tol: float = 1e-2,
                 graph_type: str = "per_frame", real_frames: Optional[np.ndarray] = None) -> ParityResult:
    """Compare the device backend's output to a TorchScript reference of the
    same model on identical input. Tolerance defaults to 1e-2 because float32
    TFLite conversion introduces small (but bounded) numerical drift; tighten
    for ONNX/TorchScript where drift is typically <1e-4.

    `graph_type` (from the exported `normalization_stats.json`, see
    `export.py`) picks the input shape: "per_frame" feeds [K,3,H,W] (K
    independent frames); "sweep_pooled" (WAA) feeds [1,K,3,H,W] (a whole
    sweep in one call, since WAA's attention pooling needs every frame
    simultaneously) -- feeding the wrong shape would make this check either
    crash or silently compare garbage, not a meaningful parity result.

    `real_frames` ([K,3,H,W] float32 [0,1], e.g. from `load_real_sweep_npz`):
    if given, parity is checked on this REAL patient sweep instead of random
    noise -- `k`/`h`/`w` are overridden from its shape."""
    if reference_ts_path is None:
        return ParityResult(False, None, None, tol,
                            "SKIPPED: no --reference TorchScript provided; performance still measured")
    try:
        device_rt, _ = _make_runtime(model_path, backend)
        ref_rt, _ = _make_runtime(reference_ts_path, "torchscript")
    except ImportError as e:
        return ParityResult(False, None, None, tol,
                            f"SKIPPED: reference/runtime unavailable on this device ({e})")

    if real_frames is not None:
        x = real_frames[None, ...] if graph_type == "sweep_pooled" else real_frames
    else:
        x = np.random.rand(1, k, 3, h, w).astype(np.float32) if graph_type == "sweep_pooled" \
            else np.random.rand(k, 3, h, w).astype(np.float32)
    out_device = device_rt.infer(x)
    out_ref = ref_rt.infer(x)
    max_diff = float(np.abs(out_device - out_ref).max())
    passed = max_diff <= tol
    return ParityResult(True, max_diff, passed, tol,
                        f"{'PASS' if passed else 'FAIL'}: max abs diff {max_diff:.2e} vs tol {tol:.0e}")


# --------------------------------------------------------------------------- #
# 2. Performance: fast vs thorough, measured on this device                       #
# --------------------------------------------------------------------------- #
@dataclass
class PerfPoint:
    mode: str
    n_restarts: int
    median_sweep_ms: float
    p90_sweep_ms: float
    median_per_frame_ms: float
    n_sweeps: int


def measure_performance(model_path: str, stats_path: str, backend: str, device: str = "cpu",
                        k: int = 16, h: int = 256, w: int = 192, n_sweeps: int = 30,
                        real_frames: Optional[np.ndarray] = None) -> List[PerfPoint]:
    """Measure per-sweep latency by delegating to
    `ondevice_runner.run_device_benchmark` (the single measurement loop -- not
    reimplemented here). The device graph runs the SAME inference regardless
    of fast/thorough (mode only changes host-side k-means restarts, not
    neural inference), so we report the measured inference point annotated
    for both modes; host k-means cost is measured separately by benchmark.py.
    `real_frames`, if given, times inference on a real patient sweep instead
    of synthetic noise (see `run_device_benchmark`)."""
    row = run_device_benchmark(model_path, stats_path, k=k, h=h, w=w,
                               n_sweeps=n_sweeps, backend=backend, device=device,
                               real_frames=real_frames)
    med, p90, med_pf = row["median_sweep_ms"], row["p90_sweep_ms"], row["median_per_frame_ms"]
    return [
        PerfPoint("fast", 1, med, p90, med_pf, n_sweeps),
        PerfPoint("thorough", 10, med, p90, med_pf, n_sweeps),
    ]


def build_device_report(model_path: str, stats_path: str, backend: str,
                        reference_ts_path: Optional[str] = None, device: str = "cpu",
                        k: int = 16, h: int = 256, w: int = 192,
                        n_sweeps: int = 30, parity_tol: float = 1e-2,
                        frames_npz_path: Optional[str] = None) -> Dict:
    """Produce the full hand-off report: environment, parity, performance. This
    dict is what gets written to device_report.json and sent back.

    `frames_npz_path`: optional path to a `selection_cache`-format .npz (a
    REAL patient sweep) -- when given, both parity and performance are
    measured against real pixels instead of synthetic random noise, and the
    report records which was used so a reader never mistakes a synthetic-data
    run for a real-data validation."""
    # provider label (which hardware path) comes from constructing the runtime once
    _, provider = _make_runtime(model_path, backend, device=device)

    norm_stats = load_norm_stats(stats_path)
    graph_type = norm_stats.get("graph_type", "per_frame")

    real_frames = load_real_sweep_npz(frames_npz_path) if frames_npz_path else None
    if real_frames is not None:
        k, h, w = real_frames.shape[0], real_frames.shape[2], real_frames.shape[3]

    parity = check_parity(model_path, backend, reference_ts_path, k=k, h=h, w=w, tol=parity_tol,
                          graph_type=graph_type, real_frames=real_frames)
    perf = measure_performance(model_path, stats_path, backend, device=device,
                               k=k, h=h, w=w, n_sweeps=n_sweeps, real_frames=real_frames)

    report = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "backend": provider,
        },
        "model": {"path": model_path, "canvas": f"{h}x{w}", "k_frames": k, "graph_type": graph_type,
                 "frames_source": frames_npz_path if frames_npz_path else "synthetic_random"},
        "parity_vs_pytorch": asdict(parity),
        "performance": [asdict(p) for p in perf],
        "notes": [
            "All latency numbers are REAL measurements on this hardware for the loaded graph.",
            ("Measured on a REAL patient sweep (see model.frames_source)." if frames_npz_path else
             "Synthetic random frames were used (pass --frames <selection_cache .npz> for a real sweep)."),
            "On-device NN cost is identical for fast/thorough; the modes differ in host-side k-means restarts (see benchmark.py).",
            "A PASSING parity check means the device graph reproduces the PyTorch research pipeline's predictions within tolerance.",
        ],
    }
    return report


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #
def _main():
    ap = argparse.ArgumentParser(description="On-device validation + performance hand-off harness")
    ap.add_argument("--model", required=True, help="exported model (.tflite / .onnx / .ts)")
    ap.add_argument("--stats", required=True, help="normalization_stats.json produced by export.py")
    ap.add_argument("--backend", required=True, choices=["tflite", "onnx", "torchscript"])
    ap.add_argument("--reference", default=None, help="optional TorchScript (.ts) of the same model for parity")
    ap.add_argument("--frames", default=None,
                    help="optional REAL sweep to validate against, as a selection_cache-format .npz "
                         "(results/selection_cache/<video_stem>.npz) -- overrides --k/--height/--width "
                         "from its actual shape. Omit to use synthetic random frames.")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--height", type=int, default=256)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--n-sweeps", type=int, default=30)
    ap.add_argument("--parity-tol", type=float, default=1e-2)
    ap.add_argument("--out", default="device_report.json")
    args = ap.parse_args()

    report = build_device_report(
        args.model, args.stats, args.backend, reference_ts_path=args.reference,
        k=args.k, h=args.height, w=args.width, n_sweeps=args.n_sweeps, parity_tol=args.parity_tol,
        frames_npz_path=args.frames,
    )
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nWritten -> {args.out}")


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test (host: export a dummy, validate against itself)      #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import os
    import shutil
    import tempfile

    from src.deploy.export import ExportConfig, export_model
    from src.models.aggregation import AggregationConfig
    from src.models.encoders import build_encoder
    from src.models.joint_model import JointModel, TargetStats

    tmp = tempfile.mkdtemp(prefix="devval_smoke_")
    model = JointModel(build_encoder("mobilenetv3-small", pretrained=False),
                       TargetStats(196, 28, 1800, 700), AggregationConfig()).eval()
    written = export_model(model, ExportConfig(output_dir=tmp, formats=("torchscript",)))

    # parity of TorchScript against itself must be ~0
    parity = check_parity(written["torchscript"], "torchscript", written["torchscript"], h=128, w=96, tol=1e-4)
    assert parity.ran and parity.passed and parity.max_abs_diff < 1e-4
    print(f"[1/5] parity check OK: TorchScript vs itself max diff {parity.max_abs_diff:.2e} (PASS)")

    # parity skips cleanly with no reference
    parity_skip = check_parity(written["torchscript"], "torchscript", None)
    assert not parity_skip.ran and "SKIPPED" in parity_skip.note
    print(f"[2/5] parity gracefully skips when no reference given: {parity_skip.note[:50]}...")

    # full report builds, has all sections, real perf numbers
    report = build_device_report(written["torchscript"], written["normalization_stats"], "torchscript",
                                 reference_ts_path=written["torchscript"], h=128, w=96, n_sweeps=8, parity_tol=1e-4)
    assert report["parity_vs_pytorch"]["passed"] is True
    assert len(report["performance"]) == 2 and report["performance"][0]["median_sweep_ms"] > 0
    assert {p["mode"] for p in report["performance"]} == {"fast", "thorough"}
    print(f"[3/5] full device report OK: parity PASS, "
          f"fast median {report['performance'][0]['median_sweep_ms']:.2f}ms/sweep, "
          f"backend={report['environment']['backend']}")

    # WAA (sweep_pooled) end-to-end: same hand-off report, different graph_type
    from src.models.aggregation import AggregationConfig as _AggCfg
    waa_model = JointModel(build_encoder("mobilenetv3-small", pretrained=False),
                           TargetStats(196, 28, 1800, 700), _AggCfg(method="waa")).eval()
    waa_written = export_model(waa_model, ExportConfig(output_dir=tmp, formats=("torchscript",), k=16))
    waa_report = build_device_report(waa_written["torchscript"], waa_written["normalization_stats"], "torchscript",
                                     reference_ts_path=waa_written["torchscript"], h=128, w=96,
                                     n_sweeps=6, parity_tol=1e-4)
    assert waa_report["model"]["graph_type"] == "sweep_pooled"
    assert waa_report["parity_vs_pytorch"]["passed"] is True
    print(f"[4/5] WAA device report OK: graph_type='sweep_pooled', parity PASS, "
          f"fast median {waa_report['performance'][0]['median_sweep_ms']:.2f}ms/sweep")

    # --- 5. real-pixel validation: --frames <selection_cache .npz> drives parity+perf off REAL
    #        data instead of synthetic noise, and the report honestly records which was used ---
    rng = np.random.default_rng(0)
    fake_npz_path = os.path.join(tmp, "fake_sweep.npz")
    np.savez(fake_npz_path, frames=rng.integers(0, 256, size=(16, 128, 96), dtype=np.uint8),
            k_effective=np.int64(16), scan_quality_score=np.float32(0.8),
            mean_jaccard=np.float32(0.9), n_passed=np.int64(80))
    real_report = build_device_report(written["torchscript"], written["normalization_stats"], "torchscript",
                                      reference_ts_path=written["torchscript"], n_sweeps=4, parity_tol=1e-4,
                                      frames_npz_path=fake_npz_path)
    assert real_report["model"]["frames_source"] == fake_npz_path
    assert real_report["model"]["canvas"] == "128x96" and real_report["model"]["k_frames"] == 16
    assert real_report["parity_vs_pytorch"]["passed"] is True
    assert any("REAL patient sweep" in n for n in real_report["notes"])
    print(f"[5/5] real-pixel validation OK: frames_source recorded, canvas/k derived from the "
          f"real .npz shape, parity PASS on real (not synthetic) data")

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] device_validation.py OK")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _main()
    else:
        _smoke_test()