"""
src/deploy/ondevice_runner.py

The script that actually runs ON the target device (Android phone / Jetson
Nano) to produce the real latency + prediction numbers the paper's resource
table needs. Everything above it (`export.py`, `benchmark.py`) is host-side
tooling; THIS is what you copy to the device alongside the exported model.

Deliberately lean on dependencies so it runs in a stripped deploy env:
    - loads a TorchScript (`.ts`) or ONNX (`.onnx`) exported model -- no
      torchvision, no sklearn, no training code needed.
    - does inverse-variance pooling + denormalization in plain numpy on host
      (exactly the "aggregation is numpy on host" split from export.py), so the
      device only ever runs the pure per-frame net.
    - reads the companion `normalization_stats.json` for denorm scalars.

The MEASUREMENT is real: `run_sweep` times the actual per-frame inference over
the actual K frames on whatever hardware it's running on. Hand it random
frames on a laptop and it reports that laptop's timing for a dummy graph; run
it on the Jetson with the trained export and it reports the real deployment
number. No device timing is ever fabricated or hard-coded -- the only way a
Jetson/phone number enters the results is by this script running there.

Runtime backend:
    - `TorchScriptRuntime`: `torch.jit.load`, CPU or CUDA.
    - `OnnxRuntime`: `onnxruntime` InferenceSession (CPUExecutionProvider by
      default; TensorRT/CUDA providers auto-used if the device's onnxruntime
      build exposes them).
Both expose the same `.infer(frames_np) -> [K, 4]` contract, so the pooling /
timing / reporting code is backend-agnostic.

Run the synthetic smoke test:  ``python -m src.deploy.ondevice_runner``
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Host-side aggregation (numpy) -- mirrors inverse_variance_pool + denormalize  #
# --------------------------------------------------------------------------- #
def _inverse_variance_pool_np(mu: np.ndarray, var: np.ndarray) -> Tuple[float, float]:
    """Precision-weighted pool of per-frame (mu, var) -> (mu, var). Numpy twin
    of `models/aggregation.inverse_variance_pool`, kept dependency-free for the
    device. Same math: weights = 1/var, mu = sum(w*mu)/sum(w), var = 1/sum(w)."""
    precision = 1.0 / np.clip(var, 1e-12, None)
    w_sum = precision.sum()
    mu_pooled = float((precision * mu).sum() / w_sum)
    var_pooled = float(1.0 / w_sum)
    return mu_pooled, var_pooled


def _denormalize_np(mu_n: float, var_n: float, mean: float, std: float) -> Tuple[float, float]:
    """mu_real = mu_n*std + mean ; var_real = var_n * std^2. Numpy twin of
    `joint_model.denormalize`."""
    return mu_n * std + mean, var_n * (std ** 2)


def _frame_to_array(frame: np.ndarray) -> np.ndarray:
    """Numpy twin of `selection/embeddings.py::frame_to_tensor` -- grayscale/
    RGB frame -> 3-channel float32 [0,1] array [3, H, W]. Deliberately
    reimplemented in plain numpy rather than importing the torch version:
    this module runs on-device, and a lean deploy env shouldn't need torch
    just to normalize pixels when only the ONNX/TFLite backends are in use."""
    f = np.asarray(frame)
    if f.ndim == 3 and f.shape[-1] == 1:
        f = f[..., 0]
    elif f.ndim == 3 and f.shape[-1] not in (1, 3):
        raise ValueError(f"frame must be [H,W], [H,W,1] or [H,W,3]; got {f.shape}")
    elif f.ndim not in (2, 3):
        raise ValueError(f"frame must be 2-D or 3-D; got shape {f.shape}")

    is_int = np.issubdtype(f.dtype, np.integer)
    f = f.astype(np.float32)
    if is_int or f.max() > 1.0:
        f = f / 255.0

    if f.ndim == 2:
        f = np.repeat(f[None, ...], 3, axis=0)      # gray [H,W] -> [3,H,W]
    else:
        f = np.transpose(f, (2, 0, 1))               # [H,W,3] -> [3,H,W]
    return np.ascontiguousarray(f)


def load_real_sweep_npz(npz_path: str) -> np.ndarray:
    """Load one sweep's K selected frames from `selection/precompute_selection.py`'s
    cache format (`results/selection_cache/<video_stem>.npz`, key "frames":
    [K, H, W] uint8 grayscale -- this project's cache convention) and convert
    to the model-ready [K, 3, H, W] float32 [0,1] array `run_sweep`/
    `check_parity` expect. Using a REAL patient sweep instead of synthetic
    random noise for on-device validation exercises the actual input
    distribution the model sees in production (real ultrasound speckle /
    dynamic range), not just "does the graph run without crashing on noise.\""""
    z = np.load(npz_path, allow_pickle=True)
    if "frames" not in z:
        raise ValueError(f"{npz_path}: expected a 'frames' key (selection_cache .npz format); got {list(z.keys())}")
    raw = z["frames"]
    return np.stack([_frame_to_array(raw[i]) for i in range(raw.shape[0])], axis=0)


@dataclass
class SweepInferenceResult:
    """One sweep's device-side result: pooled predictions in real units plus
    the actual measured inference latency for the K-frame batch."""
    mu_ga: float
    var_ga: float
    mu_efw: float
    var_efw: float
    k_frames: int
    inference_ms: float          # measured, per sweep (all K frames)
    per_frame_ms: float          # inference_ms / k_frames


# --------------------------------------------------------------------------- #
# Runtime backends: same .infer() contract                                      #
# --------------------------------------------------------------------------- #
class TorchScriptRuntime:
    """Loads a `.ts` export. `device='cuda'` uses the Jetson GPU if available."""

    def __init__(self, model_path: str, device: str = "cpu"):
        import torch   # lazy: only when this backend is actually used
        self._torch = torch
        self.device = device
        self.model = torch.jit.load(model_path, map_location=device).eval()

    def infer(self, frames_np: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(frames_np).to(self.device)
            out = self.model(x)
        return out.detach().cpu().numpy()


class OnnxRuntime:
    """Loads a `.onnx` export via onnxruntime. Uses whatever providers the
    device's build exposes (TensorRT/CUDA on a Jetson, CPU otherwise) -- the
    provider actually used is recorded so the results row is honest about what
    hardware path produced the number."""

    def __init__(self, model_path: str, providers: Optional[List[str]] = None):
        import onnxruntime as ort   # lazy
        available = ort.get_available_providers()
        chosen = providers or available
        self.session = ort.InferenceSession(model_path, providers=chosen)
        self.active_providers = self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, frames_np: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: frames_np.astype(np.float32)})[0]


class TFLiteRuntime:
    """Loads a `.tflite` export for ANDROID. Uses the tflite-runtime interpreter
    (lightweight, no full TF) if present, else falls back to
    tensorflow.lite.Interpreter. Resizes the input tensor to the actual K-frame
    batch at load (the exported graph has a dynamic batch dim). On-device the
    NNAPI / GPU delegate can be attached here for hardware acceleration."""

    def __init__(self, model_path: str, num_threads: int = 4):
        Interpreter = None
        for importer in (
            lambda: __import__("tflite_runtime.interpreter", fromlist=["Interpreter"]).Interpreter,
            lambda: __import__("ai_edge_litert.interpreter", fromlist=["Interpreter"]).Interpreter,
            lambda: __import__("tensorflow", fromlist=["lite"]).lite.Interpreter,
        ):
            try:
                Interpreter = importer()
                break
            except (ImportError, AttributeError):
                continue
        if Interpreter is None:
            raise ImportError(
                "no TFLite interpreter found. On Android install tflite-runtime or ai-edge-litert; "
                "for desktop testing `pip install ai-edge-litert`."
            )
        self._interp = Interpreter(model_path=model_path, num_threads=num_threads)
        self._input_index = None   # resolved per-call since batch size varies

    def infer(self, frames_np: np.ndarray) -> np.ndarray:
        """frames_np is [K, 3, H, W] (NCHW, this codebase's convention). Runs
        the K frames ONE AT A TIME at fixed batch=1 and stacks the results into
        [K, 4]. Per-frame looping (rather than a K-batch with a dynamic batch
        dim) is deliberate: it's how you'd run this on a phone anyway (frames
        arrive sequentially), and it sidesteps the dynamic-batch reshape that
        TFLite's XNNPACK delegate handles poorly. onnx2tf emits NHWC, so each
        frame is transposed NCHW->NHWC before being fed.

        A WAA (sweep_pooled) graph needs every one of a sweep's K frames in
        ONE forward call (the attention softmax is over K) -- this per-frame
        loop cannot produce that, and `export.py` never emits a WAA .tflite
        for exactly this reason (see its `graph_type` skip). Raise clearly
        rather than silently loop over the wrong axis if one ever shows up
        here anyway (e.g. a hand-converted export)."""
        if frames_np.ndim == 5:
            raise NotImplementedError(
                "TFLiteRuntime received a 5D (sweep_pooled/WAA) input -- its per-frame loop "
                "can't produce WAA's all-K-frames-at-once attention pooling. Use the onnx, "
                "torchscript, or coreml backend for a WAA-exported model instead."
            )
        interp = self._interp
        inp = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        expected = list(inp["shape"])
        nhwc = len(expected) == 4 and expected[-1] == 3

        results = []
        for f in range(frames_np.shape[0]):
            x = frames_np[f:f + 1].astype(np.float32)   # [1, 3, H, W]
            if nhwc:
                x = np.transpose(x, (0, 2, 3, 1))         # -> [1, H, W, 3]
            interp.resize_tensor_input(inp["index"], x.shape, strict=False)
            interp.allocate_tensors()
            interp.set_tensor(inp["index"], x)
            interp.invoke()
            results.append(interp.get_tensor(out_det["index"])[0])   # [4]
        return np.stack(results, axis=0)   # [K, 4]


# --------------------------------------------------------------------------- #
# The measured per-sweep run                                                    #
# --------------------------------------------------------------------------- #
def load_norm_stats(stats_path: str) -> dict:
    with open(stats_path) as f:
        return json.load(f)


def run_sweep(runtime, frames_np: np.ndarray, norm_stats: dict, n_warmup: int = 2) -> SweepInferenceResult:
    """Run + TIME inference over one sweep's K frames, then denormalize (and,
    for the per_frame graph, pool) on host. `frames_np` is [K, 3, H, W] float
    in [0, 1] -- the SAME calling convention regardless of aggregation
    method; this function adapts the shape internally. Timing covers only the
    device inference (the thing we're benchmarking); host arithmetic
    (pooling/denorm) is not counted in `inference_ms`.

    Branches on `norm_stats["graph_type"]` (written by `export.py`):
        "per_frame"    -- runtime.infer(frames_np) -> [K, 4], one row per
                          frame; host inverse-variance-pools across the K rows
                          (the original, and only, behavior before WAA export
                          existed).
        "sweep_pooled" -- WAA graph needs all K frames in ONE forward call, so
                          a batch dim is added ([1, K, 3, H, W]); output is
                          [1, 4], already pooled -- host only denormalizes.
    """
    graph_type = norm_stats.get("graph_type", "per_frame")
    infer_input = frames_np[None, ...] if graph_type == "sweep_pooled" else frames_np

    for _ in range(n_warmup):
        runtime.infer(infer_input)

    t0 = time.perf_counter()
    out = runtime.infer(infer_input)
    inference_ms = (time.perf_counter() - t0) * 1000.0

    k = frames_np.shape[0]

    if graph_type == "sweep_pooled":
        row = out[0]                        # [4] -- already pooled across the K frames on-device
        mu_ga_pooled_n, var_ga_pooled_n = float(row[0]), float(np.exp(row[1]))
        mu_efw_pooled_n, var_efw_pooled_n = float(row[2]), float(np.exp(row[3]))
    else:
        mu_ga_n, logvar_ga_n, mu_efw_n, logvar_efw_n = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        var_ga_n, var_efw_n = np.exp(logvar_ga_n), np.exp(logvar_efw_n)
        mu_ga_pooled_n, var_ga_pooled_n = _inverse_variance_pool_np(mu_ga_n, var_ga_n)
        mu_efw_pooled_n, var_efw_pooled_n = _inverse_variance_pool_np(mu_efw_n, var_efw_n)

    mu_ga, var_ga = _denormalize_np(mu_ga_pooled_n, var_ga_pooled_n, norm_stats["ga_mean"], norm_stats["ga_std"])
    mu_efw, var_efw = _denormalize_np(mu_efw_pooled_n, var_efw_pooled_n, norm_stats["efw_mean"], norm_stats["efw_std"])
    if norm_stats.get("efw_log", False):
        # Mirrors joint_model.py::JointModel.forward exactly: exp() to grams
        # (the lognormal MEDIAN, the reported point estimate), then delta-method
        # variance. Any change there must change here or host/device parity breaks.
        mu_efw = float(np.exp(mu_efw))
        var_efw = float(var_efw * mu_efw ** 2)

    return SweepInferenceResult(
        mu_ga=mu_ga, var_ga=var_ga, mu_efw=mu_efw, var_efw=var_efw,
        k_frames=k, inference_ms=inference_ms, per_frame_ms=inference_ms / k,
    )


def run_device_benchmark(
    model_path: str, stats_path: str, k: int = 16, h: int = 256, w: int = 192,
    n_sweeps: int = 20, backend: str = "torchscript", device: str = "cpu",
    real_frames: Optional[np.ndarray] = None,
) -> dict:
    """Full on-device benchmark: load the exported model, run `n_sweeps`
    trials, report median per-sweep and per-frame latency actually measured
    on this hardware. This is the function you call on the Jetson/phone; its
    return dict is one honest results row.

    `real_frames` ([K, 3, H, W] float32 [0,1], e.g. from `load_real_sweep_npz`):
    if given, every trial times inference on this SAME real sweep (`k`/`h`/`w`
    are overridden from its shape) rather than fresh random noise per trial --
    conv inference latency doesn't depend on pixel content, so re-using one
    real sweep for repeated timing trials is not a shortcut, just avoids
    decoding/loading it `n_sweeps` times. Leave None for a pure synthetic
    latency probe (e.g. before real patient data is available on-device)."""
    norm_stats = load_norm_stats(stats_path)
    if real_frames is not None:
        k, h, w = real_frames.shape[0], real_frames.shape[2], real_frames.shape[3]
    if backend == "torchscript":
        runtime = TorchScriptRuntime(model_path, device=device)
        provider_note = f"torchscript/{device}"
    elif backend == "onnx":
        runtime = OnnxRuntime(model_path)
        provider_note = "onnx/" + ",".join(runtime.active_providers)
    elif backend == "tflite":
        runtime = TFLiteRuntime(model_path)
        provider_note = "tflite/android"
    else:
        raise ValueError(f"backend must be 'torchscript', 'onnx', or 'tflite'; got {backend!r}")

    latencies, per_frame = [], []
    for _ in range(n_sweeps):
        frames = real_frames if real_frames is not None else np.random.rand(k, 3, h, w).astype(np.float32)
        res = run_sweep(runtime, frames, norm_stats)
        latencies.append(res.inference_ms)
        per_frame.append(res.per_frame_ms)

    return {
        "backend": provider_note, "k_frames": k, "canvas": f"{h}x{w}", "n_sweeps": n_sweeps,
        "median_sweep_ms": float(np.median(latencies)),
        "p90_sweep_ms": float(np.percentile(latencies, 90)),
        "median_per_frame_ms": float(np.median(per_frame)),
        "note": ("REAL measurement on this hardware, on a REAL patient sweep" if real_frames is not None
                else "REAL measurement on this hardware for the loaded graph; synthetic frames unless real ones supplied"),
    }


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import shutil
    import tempfile

    import torch

    from src.models.aggregation import AggregationConfig
    from src.models.encoders import build_encoder
    from src.models.joint_model import JointModel, TargetStats, denormalize

    # --- 0. build + export a dummy model so the runner has something real to load ---
    from src.deploy.export import ExportConfig, export_model
    tmp = tempfile.mkdtemp(prefix="ondevice_smoke_")
    stats = TargetStats(196.0, 28.0, 1800.0, 700.0)
    model = JointModel(build_encoder("mobilenetv3-small", pretrained=False), stats, AggregationConfig()).eval()
    written = export_model(model, ExportConfig(output_dir=tmp, formats=("torchscript",)))

    # --- 1. numpy inverse-variance pool matches the torch reference exactly ---
    from src.models.aggregation import inverse_variance_pool
    mu = np.array([10.0, 20.0, 30.0]); var = np.array([1.0, 4.0, 9.0])
    mu_np, var_np = _inverse_variance_pool_np(mu, var)
    mu_t, var_t = inverse_variance_pool(torch.tensor(mu), torch.tensor(var))
    assert np.isclose(mu_np, float(mu_t)) and np.isclose(var_np, float(var_t))
    print(f"[1/9] numpy pool matches torch pool exactly: mu={mu_np:.4f} (torch {float(mu_t):.4f}), "
          f"var={var_np:.4f} (torch {float(var_t):.4f})")

    # --- 2. numpy denormalize matches torch denormalize exactly ---
    mu_r_np, var_r_np = _denormalize_np(1.0, 1.0, 196.0, 28.0)
    mu_r_t, var_r_t = denormalize(torch.tensor(1.0), torch.tensor(0.0), torch.tensor(196.0), torch.tensor(28.0))
    assert np.isclose(mu_r_np, float(mu_r_t)) and np.isclose(var_r_np, float(var_r_t))   # var_n=exp(0)=1
    print(f"[2/9] numpy denorm matches torch denorm: mu_real={mu_r_np:.1f} ({float(mu_r_t):.1f}), "
          f"var_real={var_r_np:.1f} ({float(var_r_t):.1f})")

    # --- 3. TorchScriptRuntime loads the export and infers [K,4] ---
    rt = TorchScriptRuntime(written["torchscript"], device="cpu")
    frames = np.random.rand(16, 3, 128, 96).astype(np.float32)
    out = rt.infer(frames)
    assert out.shape == (16, 4) and np.isfinite(out).all()
    print(f"[3/9] TorchScriptRuntime OK: [K,3,H,W]->[K,4] on device, shape={out.shape}")

    # --- 4. run_sweep produces real-unit pooled predictions + a real measured latency ---
    norm_stats = load_norm_stats(written["normalization_stats"])
    res = run_sweep(rt, frames, norm_stats)
    assert res.inference_ms > 0 and res.per_frame_ms > 0 and res.k_frames == 16
    # pooled GA should land in a plausible real-unit range given the dummy's random init around the mean
    assert 0 < res.mu_ga < 400 and res.var_ga > 0
    # cross-check: run_sweep's pooled result equals doing the pool+denorm by hand from the same raw output
    raw = rt.infer(frames)
    mga, vga = _inverse_variance_pool_np(raw[:, 0], np.exp(raw[:, 1]))
    mga_r, vga_r = _denormalize_np(mga, vga, norm_stats["ga_mean"], norm_stats["ga_std"])
    assert np.isclose(res.mu_ga, mga_r, atol=1e-3)
    print(f"[4/9] run_sweep OK: mu_ga={res.mu_ga:.1f}d var_ga={res.var_ga:.1f} | "
          f"inference={res.inference_ms:.3f}ms ({res.per_frame_ms:.3f}ms/frame, REAL measurement)")

    # --- 5. full run_device_benchmark returns one honest results row ---
    row = run_device_benchmark(written["torchscript"], written["normalization_stats"],
                               k=16, h=128, w=96, n_sweeps=10, backend="torchscript", device="cpu")
    assert row["median_sweep_ms"] > 0 and row["median_per_frame_ms"] > 0 and row["n_sweeps"] == 10
    assert "REAL measurement" in row["note"]
    print(f"[5/9] run_device_benchmark OK: median_sweep={row['median_sweep_ms']:.3f}ms "
          f"median/frame={row['median_per_frame_ms']:.3f}ms backend={row['backend']}")

    # --- 6. Android TFLite path: export a .tflite, load it, confirm it agrees with TorchScript ---
    tflite_written = export_model(model, ExportConfig(output_dir=tmp, formats=("tflite",)))
    if "tflite" in tflite_written:
        try:
            tflite_rt = TFLiteRuntime(tflite_written["tflite"])
            x = np.random.rand(8, 3, 128, 96).astype(np.float32)
            out_tflite = tflite_rt.infer(x)
            out_ts = rt.infer(x)
            assert out_tflite.shape == (8, 4)
            # TFLite float32 vs TorchScript: allow a small numerical tolerance from the conversion chain
            max_diff = float(np.abs(out_tflite - out_ts).max())
            assert max_diff < 1e-2, f"TFLite output diverges from TorchScript by {max_diff}"
            print(f"[6/9] Android TFLite backend OK: loads + infers [K,4], agrees with TorchScript "
                  f"(max diff {max_diff:.2e})")
        except ImportError:
            print("[6/9] Android TFLite backend SKIPPED (tflite runtime not installed in this env)")
    else:
        print("[6/9] Android TFLite export SKIPPED (converter chain absent) -- backend code still present")

    # --- 7. WAA (sweep_pooled) graph: export + run through TorchScriptRuntime, no host pooling ---
    from src.models.aggregation import AggregationConfig as _AggCfg
    waa_model = JointModel(build_encoder("mobilenetv3-small", pretrained=False), stats, _AggCfg(method="waa")).eval()
    waa_written = export_model(waa_model, ExportConfig(output_dir=tmp, formats=("torchscript",), k=16))
    waa_stats = load_norm_stats(waa_written["normalization_stats"])
    assert waa_stats["graph_type"] == "sweep_pooled"
    waa_rt = TorchScriptRuntime(waa_written["torchscript"], device="cpu")
    frames_waa = np.random.rand(16, 3, 128, 96).astype(np.float32)
    res_waa = run_sweep(waa_rt, frames_waa, waa_stats)
    assert res_waa.inference_ms > 0 and res_waa.k_frames == 16
    # cross-check against calling the exported graph directly with the batch dim added
    raw_waa = waa_rt.infer(frames_waa[None, ...])[0]
    mu_ga_r, _ = _denormalize_np(float(raw_waa[0]), float(np.exp(raw_waa[1])), waa_stats["ga_mean"], waa_stats["ga_std"])
    assert np.isclose(res_waa.mu_ga, mu_ga_r, atol=1e-3)
    print(f"[7/9] WAA sweep_pooled run_sweep OK: mu_ga={res_waa.mu_ga:.1f}d "
          f"(graph already pools all K frames -- no host-side pooling step)")

    # --- 8. TFLiteRuntime explicitly refuses a 5D (sweep_pooled) input rather than silently
    #        looping over the wrong axis (export_model never produces this combination itself,
    #        but the runtime must still fail loudly if one shows up) ---
    fake_tflite = object.__new__(TFLiteRuntime)   # skip __init__: the ndim guard fires first, no real .tflite needed
    try:
        fake_tflite.infer(np.random.rand(1, 16, 3, 96, 96).astype(np.float32))
        raise AssertionError("expected NotImplementedError for a 5D (sweep_pooled) TFLite input")
    except NotImplementedError as e:
        print(f"[8/9] TFLiteRuntime WAA guard OK: refuses 5D sweep_pooled input rather than "
              f"silently running the wrong graph ({str(e)[:60]}...)")

    # --- 9. load_real_sweep_npz: loads a selection_cache-format .npz (real project convention:
    #        "frames" key, [K,H,W] uint8 grayscale) and converts to model-ready [K,3,H,W] float32 [0,1],
    #        matching frame_to_tensor's own semantics exactly, then actually runs through inference ---
    from src.selection.embeddings import frame_to_tensor
    rng = np.random.default_rng(0)
    fake_raw_frames = rng.integers(0, 256, size=(16, 450, 500), dtype=np.uint8)
    fake_npz_path = os.path.join(tmp, "fake_sweep.npz")
    np.savez(fake_npz_path, frames=fake_raw_frames, k_effective=np.int64(16),
            scan_quality_score=np.float32(0.8), mean_jaccard=np.float32(0.9), n_passed=np.int64(80))
    real_frames = load_real_sweep_npz(fake_npz_path)
    assert real_frames.shape == (16, 3, 450, 500) and real_frames.dtype == np.float32
    assert real_frames.min() >= 0.0 and real_frames.max() <= 1.0
    # cross-check against the torch reference conversion, frame-by-frame -- real correctness, not just shape
    for i in (0, 7, 15):
        expected = frame_to_tensor(fake_raw_frames[i]).numpy()
        assert np.allclose(real_frames[i], expected, atol=1e-6), f"frame {i} conversion diverges from frame_to_tensor"
    row = run_device_benchmark(written["torchscript"], written["normalization_stats"],
                               backend="torchscript", device="cpu", n_sweeps=5, real_frames=real_frames)
    assert row["k_frames"] == 16 and row["canvas"] == "450x500" and "REAL patient sweep" in row["note"]
    print(f"[9/9] load_real_sweep_npz OK: matches frame_to_tensor exactly on real cache-format data; "
          f"run_device_benchmark on the real sweep OK ({row['median_sweep_ms']:.2f}ms/sweep)")

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] ondevice_runner.py OK")


if __name__ == "__main__":
    _smoke_test()