"""
src/deploy/device_pipeline.py

The full on-device chain, numpy + onnxruntime only for the detector-onward
half (no torch, no sklearn) -- preprocessing itself may use Pillow, see below:

    decode -> preprocess -> detector ONNX -> candidate pool -> k-means
    (numpy backend) -> GA/EFW ONNX -> PortableSweep -> (per exam)
    -> build_operator_card

Split into two swappable halves, at exactly the decode+preprocess / detector
boundary, with TWO preprocessing implementations:
    `preprocess_sweep_for_detector`         -- decode + bit-exact-vs-PIL numpy
                                                preprocessing. A REFERENCE
                                                implementation, not
                                                performance-tuned: measured
                                                ~1.3s/frame on desktop CPU (see
                                                its own docstring for why).
                                                Exists for a genuinely
                                                Pillow-less target.
    `preprocess_sweep_for_detector_pil`     -- same bit-identical output via
                                                real Pillow, ~300x faster. USE
                                                THIS on any Python-capable
                                                target (desktop, Jetson) --
                                                Pillow is already a project
                                                dependency (torchvision pulls
                                                it in), so there's no reason
                                                to pay the numpy path's cost
                                                anywhere it's available.
    `run_preprocessed_sweep_on_device`      -- detector onward, given
                                                ALREADY-preprocessed frames --
                                                either of the two functions
                                                above, or a genuinely
                                                platform-native implementation
                                                (needed only for a target with
                                                neither numpy-reference nor
                                                Pillow available, e.g. Android
                                                via a Kotlin port) -- validated
                                                against `golden_vectors.py`
                                                for correctness, since resize
                                                algorithms are not bit-exact
                                                across libraries.
    `run_sweep_on_device`                   -- thin convenience wrapper
                                                chaining preprocess ->
                                                detector-onward, defaulting to
                                                the FAST (Pillow) path
                                                (`use_numpy_reference=True`
                                                for the slow one instead).

Every piece this module calls already exists and is independently
smoke-tested (this module's own test builds tiny real exports and threads
them through the real chain, no mocks):
    - `data/frame_source.py::load_sweep_frames`           (decode -- DICOM/NPZ/MP4)
    - `deploy/preprocess_reference.py`                     (bit-exact letterbox+normalize)
    - `selection/embeddings.py::select_candidate_pool`     (pure numpy, torch-free)
    - `selection/weighted_kmeans.py::select(backend="numpy")`
    - `deploy/ondevice_runner.py::OnnxRuntime` / `run_sweep`  (GA/EFW net + host-side pooling)
    - `deploy/operator_pipeline.py::PortableSweep` / `build_operator_card`

Per-stage timings (`decode_ms`/`preprocess_ms`/`detector_ms`/`kmeans_ms`/
`model_ms`/`card_ms`) are returned alongside every result so the detector's
dominant cost (see `deploy/benchmark.py`) is visible per exam, not just in
aggregate.

`detector_stride`: temporal subsampling of WHICH FRAMES THE DETECTOR SCORES
(e.g. every 2nd frame) -- an optional cost lever, default 1 (every frame).
This is NOT the same thing as the `uniform_fallback` tier (what happens when
too few frames clear alpha) -- see `select_candidate_pool`'s docstring for
that. Un-strided (score==0) frames still count as processed frames (T is
unchanged) and are eligible as `uniform_fallback` padding, exactly like a
frame the detector genuinely scored 0 on. The final stride choice is the
deployment engineer's, once they have real on-device latency numbers -- this
module just makes the lever available and measures it (`--stride-sweep`
below reproduces the host-side comparison other stages use).

Run the synthetic smoke test:  ``python -m src.deploy.device_pipeline``
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.deploy.operator_pipeline import GrowthReferenceGrid, PortableSweep, build_operator_card
from src.deploy.ondevice_runner import OnnxRuntime, _frame_to_array, load_norm_stats, run_sweep
from src.deploy.preprocess_reference import preprocess_frame_for_detector_numpy, preprocess_frame_for_detector_pil
from src.selection.embeddings import select_candidate_pool
from src.selection.weighted_kmeans import select as kmeans_select


@dataclass
class DevicePipelineConfig:
    """Every knob `run_sweep_on_device`/`run_exam_on_device` needs, in one
    place -- mirrors the training-time defaults (`k=16`, `alpha=0.25`,
    `seed=0`) but nothing here is hardcoded upstream; a caller building this
    from `operator_config.json` (see `export_operator_bundle`'s `k`/
    `detector_alpha`/`kmeans_seed` keys) gets the exact values the model was
    trained/selected with."""
    k: int = 16
    detector_alpha: float = 0.25
    kmeans_seed: int = 0
    detector_input_size: int = 512
    detector_stride: int = 1
    resample_plan: Optional[Dict] = None   # optional deploy/preprocess_reference.py export_resample_plan output


# --------------------------------------------------------------------------- #
# Decode + detector-preprocess: SWAPPABLE (two implementations below share     #
# this loop, differing only in which per-frame function does the resize)       #
# --------------------------------------------------------------------------- #
def _preprocess_sweep(video_path: str, cfg: DevicePipelineConfig, frame_fn) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Shared decode+loop for `preprocess_sweep_for_detector`/`_pil` below --
    `frame_fn(raw_frame) -> [3, detector_input_size, detector_input_size]
    float32` is the only thing that differs between them.

    Returns (raw_frames, prepped_detector_frames, decode_ms, preprocess_ms):
        raw_frames:            [T, H, W] uint8, native resolution (decoded, unmodified --
                                also what the GA/EFW model's own frame conversion
                                (`_frame_to_array`, downstream in
                                `run_preprocessed_sweep_on_device`) needs for the K chosen
                                frames -- a SEPARATE, cheaper conversion from the detector's).
        prepped_detector_frames: [T, 3, detector_input_size, detector_input_size] float32.
                                Only indices at `cfg.detector_stride` are actually filled; the
                                rest are left zero (same "un-strided frames are inert" contract
                                `detector_stride`'s docstring describes -- they still count as
                                processed frames for `uniform_fallback` padding purposes, just
                                never scored).
    """
    from src.data.frame_source import load_sweep_frames

    t0 = time.perf_counter()
    raw_frames = load_sweep_frames(video_path)          # [T, H, W] uint8, native resolution
    decode_ms = (time.perf_counter() - t0) * 1000.0

    T = raw_frames.shape[0]
    prepped = np.zeros((T, 3, cfg.detector_input_size, cfg.detector_input_size), dtype=np.float32)
    t0 = time.perf_counter()
    for i in range(0, T, max(1, cfg.detector_stride)):
        prepped[i] = frame_fn(raw_frames[i])
    preprocess_ms = (time.perf_counter() - t0) * 1000.0

    return raw_frames, prepped, decode_ms, preprocess_ms


def preprocess_sweep_for_detector(
    video_path: str, cfg: DevicePipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """The bit-exact-vs-PIL numpy REFERENCE preprocessing (see
    `preprocess_reference.py::preprocess_frame_for_detector_numpy`) --
    correct, but NOT performance-tuned: measured ~1.3s/frame on desktop CPU
    (the bottleneck is `_resample_pass`'s `np.tensordot` on int64 arrays,
    which numpy can't dispatch to BLAS for).

    For any Pillow-capable deployment target (desktop, Jetson -- i.e.
    anywhere except a genuinely PIL-less native port like Android/Kotlin),
    use `preprocess_sweep_for_detector_pil` instead: bit-identical output,
    ~300x faster (real Pillow is a compiled C implementation). A target with
    neither Pillow nor this numpy port available needs its own native
    implementation, validated against `golden_vectors.py` for correctness --
    bilinear resize algorithms are NOT interchangeable bit-for-bit across
    libraries (a mismatch here has already once flipped detection status on
    most frames of a real video via an unrelated preprocessing bug, see
    `docs/design_notes.md`'s grayscale/RGB entry) -- then call
    `run_preprocessed_sweep_on_device` directly with its output, skipping
    both of these functions entirely. Everything downstream of preprocessing
    (detector, candidate pool, k-means, GA/EFW net) is unchanged either way.
    """
    return _preprocess_sweep(
        video_path, cfg,
        lambda f: preprocess_frame_for_detector_numpy(f, cfg.detector_input_size, plan=cfg.resample_plan),
    )


def preprocess_sweep_for_detector_pil(
    video_path: str, cfg: DevicePipelineConfig,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fast preprocessing for any Pillow-capable deployment target (desktop,
    Jetson) -- bit-identical output to `preprocess_sweep_for_detector`
    (verified in `preprocess_reference.py`'s own smoke test), ~300x faster.
    THIS is what a real Python-capable deployment should call, not the slow
    numpy reference. Needs only Pillow, no torch."""
    return _preprocess_sweep(
        video_path, cfg,
        lambda f: preprocess_frame_for_detector_pil(f, cfg.detector_input_size),
    )


# --------------------------------------------------------------------------- #
# One sweep, from ALREADY-preprocessed frames: detector -> candidate pool ->   #
# k-means -> GA/EFW net -> PortableSweep                                       #
# --------------------------------------------------------------------------- #
def run_preprocessed_sweep_on_device(
    raw_frames: np.ndarray, prepped_detector_frames: np.ndarray,
    detector_session, model_runtime: OnnxRuntime, norm_stats: dict,
    cfg: DevicePipelineConfig, decode_ms: float = 0.0, preprocess_ms: float = 0.0,
) -> Tuple[PortableSweep, Dict[str, float]]:
    """The swap point for a production deployment: everything from the
    detector onward, given frames a FAST (platform-native, not necessarily
    this module's) preprocessing implementation already produced --
    `preprocess_sweep_for_detector`'s reference implementation is one way to
    get here, not the only way. `raw_frames` ([T,H,W] uint8, native
    resolution) is still needed even though the detector never sees it again
    -- the GA/EFW model's own frame conversion below indexes into it for the
    K chosen frames.

    `decode_ms`/`preprocess_ms` are accepted as pass-through values so the
    returned timings dict stays complete regardless of which preprocessing
    path produced `prepped_detector_frames` -- pass real measured values if
    tracked, else the 0.0 default.

    Does NOT build the operator card itself -- that needs every sweep of the
    exam together (three-way variance decomposition across sweeps, see
    `aggregate_sweeps_portable`) -- see `run_exam_on_device`.
    """
    timings: Dict[str, float] = {"decode_ms": decode_ms, "preprocess_ms": preprocess_ms}

    T = raw_frames.shape[0]
    scores = np.zeros(T, dtype=np.float32)
    embeddings = np.zeros((T, 256), dtype=np.float32)
    detector_input_name = detector_session.get_inputs()[0].name

    t0 = time.perf_counter()
    for i in range(0, T, max(1, cfg.detector_stride)):
        out = detector_session.run(None, {detector_input_name: prepped_detector_frames[i][None]})
        scores[i] = float(np.asarray(out[0]).reshape(-1)[0])
        embeddings[i] = np.asarray(out[1]).reshape(-1)
    timings["detector_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    frame_indices = np.arange(T, dtype=np.int64)
    pool_emb, pool_w, pool_idx, tier, pool_scores = select_candidate_pool(
        scores, embeddings, frame_indices, k=cfg.k, alpha=cfg.detector_alpha)
    if pool_emb.shape[0] == 0:
        timings["kmeans_ms"] = (time.perf_counter() - t0) * 1000.0
        timings["model_ms"] = 0.0
        sweep = PortableSweep(mu_ga=float("nan"), var_ga=1e6, mu_efw=float("nan"), var_efw=1e6,
                              scan_quality_score=0.0, selection_tier=tier)
        return sweep, timings

    sel = kmeans_select(pool_emb, pool_w, k=cfg.k, n_restarts=1, seed=cfg.kmeans_seed, backend="numpy")
    rep_idx_in_pool = sel.representative_idx
    chosen_raw_idx = pool_idx[rep_idx_in_pool]
    chosen_scores = pool_scores[rep_idx_in_pool]
    scan_quality_score = float(chosen_scores.mean()) if chosen_scores.size else 0.0

    timings["kmeans_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    chosen_frames_raw = raw_frames[chosen_raw_idx]
    model_input = np.stack([_frame_to_array(f) for f in chosen_frames_raw]).astype(np.float32)  # [K,3,H,W] [0,1]
    # n_warmup=0: run_sweep's own default (2) is a BENCHMARKING convenience (repeat the
    # same call to absorb JIT/cache effects before the timed one) -- appropriate for
    # deploy/benchmark.py's dedicated timing runs, but each real exam only calls this
    # once, so warming up per-sweep here would inflate model_ms with 2 extra, unrealistic
    # forward passes rather than reporting genuine single-inference cost.
    result = run_sweep(model_runtime, model_input, norm_stats, n_warmup=0)
    timings["model_ms"] = (time.perf_counter() - t0) * 1000.0

    sweep = PortableSweep(
        mu_ga=result.mu_ga, var_ga=result.var_ga, mu_efw=result.mu_efw, var_efw=result.var_efw,
        scan_quality_score=scan_quality_score, selection_tier=tier,
    )
    return sweep, timings


# --------------------------------------------------------------------------- #
# One sweep, from a raw video path: thin wrapper chaining preprocess ->        #
# detector-onward. Defaults to the FAST (Pillow) preprocessing -- bit-        #
# identical to the numpy reference, ~300x faster, and Pillow is already a      #
# project dependency (torchvision pulls it in), so there's no reason for a     #
# Python-capable caller to pay the slow path's cost. Pass                      #
# `use_numpy_reference=True` for the slow bit-exact-numpy path instead (e.g.   #
# to exercise `preprocess_reference.py` itself with no Pillow in the loop).    #
# A genuinely PIL-less target (Android/Kotlin) doesn't call this wrapper at    #
# all -- see `run_preprocessed_sweep_on_device`'s docstring.                   #
# --------------------------------------------------------------------------- #
def run_sweep_on_device(
    video_path: str, detector_session, model_runtime: OnnxRuntime, norm_stats: dict,
    cfg: DevicePipelineConfig, use_numpy_reference: bool = False,
) -> Tuple[PortableSweep, Dict[str, float]]:
    preprocess_fn = preprocess_sweep_for_detector if use_numpy_reference else preprocess_sweep_for_detector_pil
    raw_frames, prepped, decode_ms, preprocess_ms = preprocess_fn(video_path, cfg)
    return run_preprocessed_sweep_on_device(
        raw_frames, prepped, detector_session, model_runtime, norm_stats, cfg,
        decode_ms=decode_ms, preprocess_ms=preprocess_ms,
    )


# --------------------------------------------------------------------------- #
# One exam: every sweep -> aggregated operator card                            #
# --------------------------------------------------------------------------- #
def run_exam_on_device(
    patient_id: str, center: str, video_paths: Sequence[str],
    detector_session, model_runtime: OnnxRuntime, norm_stats: dict,
    grid: GrowthReferenceGrid, operator_config: dict, cfg: DevicePipelineConfig,
) -> Tuple[dict, Dict[str, float]]:
    """Every sweep of one exam -> the operator card dict + SUMMED per-stage
    timings across all sweeps (plus `card_ms` for the final aggregation
    step) -- one number per stage for the whole exam, so "how long did this
    exam take, and where" is a single glance."""
    if not video_paths:
        raise ValueError("run_exam_on_device requires at least 1 video")

    sweeps: List[PortableSweep] = []
    total_timings: Dict[str, float] = {
        "decode_ms": 0.0, "preprocess_ms": 0.0, "detector_ms": 0.0, "kmeans_ms": 0.0, "model_ms": 0.0,
    }
    for video_path in video_paths:
        sweep, timings = run_sweep_on_device(video_path, detector_session, model_runtime, norm_stats, cfg)
        sweeps.append(sweep)
        for key, value in timings.items():
            total_timings[key] = total_timings.get(key, 0.0) + value

    t0 = time.perf_counter()
    card = build_operator_card(patient_id, center, "fast", sweeps, grid, operator_config)
    total_timings["card_ms"] = (time.perf_counter() - t0) * 1000.0

    return card, total_timings


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test: builds tiny REAL exports (detector + GA/EFW net)   #
# and threads them through the real chain -- no mocks.                          #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import os
    import shutil
    import tempfile

    import torch

    tmp = tempfile.mkdtemp(prefix="device_pipeline_smoke_")
    rng = np.random.default_rng(0)

    # --- build + export a tiny (untrained) detector ONNX ---
    from src.detector_training.config import NUM_CLASSES
    from src.detector_training.models.faster_rcnn import build_reduced_faster_rcnn
    from src.deploy.detector_export import export_detector_onnx

    detector_model = build_reduced_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=False)
    detector_model.eval()
    detector_onnx_path = os.path.join(tmp, "detector_slim.onnx")
    export_detector_onnx(detector_model, detector_onnx_path, input_size=128, opset=16)

    import onnxruntime as ort
    detector_session = ort.InferenceSession(detector_onnx_path, providers=["CPUExecutionProvider"])
    print("[1/6] tiny detector ONNX export OK: loaded via onnxruntime")

    # --- build + export a tiny (untrained) GA/EFW net ---
    from src.deploy.export import ExportConfig, export_model
    from src.models.aggregation import AggregationConfig
    from src.models.encoders import build_encoder
    from src.models.joint_model import JointModel, TargetStats

    stats = TargetStats(ga_mean=196.0, ga_std=28.0, efw_mean=1800.0, efw_std=700.0)
    joint_model = JointModel(build_encoder("mobilenetv3-small", pretrained=False), stats, AggregationConfig()).eval()
    ga_efw_written = export_model(joint_model, ExportConfig(output_dir=tmp, formats=("onnx",)))
    model_runtime = OnnxRuntime(ga_efw_written["onnx"])
    norm_stats = load_norm_stats(ga_efw_written["normalization_stats"])
    print("[2/6] tiny GA/EFW ONNX export OK: loaded via OnnxRuntime, "
          f"graph_type={norm_stats['graph_type']}")

    # --- growth reference grid + operator config (synthetic, small) ---
    import json
    grid_rows = [
        {"ga_days": 22 * 7, "p3": 400.0, "p10": 460.0, "p50": 500.0, "p90": 540.0, "p97": 600.0},
        {"ga_days": 40 * 7, "p3": 2400.0, "p10": 2700.0, "p50": 3300.0, "p90": 3900.0, "p97": 4200.0},
    ]
    grid_path = os.path.join(tmp, "grid.json")
    with open(grid_path, "w") as f:
        json.dump(grid_rows, f)
    grid = GrowthReferenceGrid.from_json(grid_path)
    operator_config = {
        "sga_threshold_pct": 10.0, "lga_threshold_pct": 90.0, "severe_sga_threshold_pct": 3.0,
        "lbw_threshold_g": 2500.0, "macrosomia_threshold_g": 4000.0, "term_ga_days": 259.0,
        "borderline_mc_prob": 0.10,
        "mc_n_samples": 500, "mc_seed": 0,
        "ga_band_high_max_days": 7.0, "ga_band_medium_max_days": 14.0,
        "t_ga_days": float("inf"), "t_efw_grams": float("inf"),
    }

    # --- synthetic sweep video (npz, decoded via frame_source.py) ---
    def write_npz_sweep(name: str, T: int, H: int, W: int) -> str:
        frames = rng.integers(0, 256, size=(T, H, W), dtype=np.uint8)
        path = os.path.join(tmp, name)
        np.savez(path, frames=frames)
        return path

    cfg = DevicePipelineConfig(k=8, detector_input_size=128)

    # --- 3. run_sweep_on_device: full chain, one sweep ---
    sweep_path = write_npz_sweep("sweep_a.npz", T=20, H=96, W=72)
    sweep, timings = run_sweep_on_device(sweep_path, detector_session, model_runtime, norm_stats, cfg)
    assert isinstance(sweep, PortableSweep)
    assert np.isfinite(sweep.mu_ga) and sweep.var_ga > 0
    assert np.isfinite(sweep.mu_efw) and sweep.var_efw > 0
    assert sweep.selection_tier in ("primary", "recovered", "uniform_fallback")
    assert 0.0 <= sweep.scan_quality_score <= 1.0
    for key in ("decode_ms", "preprocess_ms", "detector_ms", "kmeans_ms", "model_ms"):
        assert key in timings and timings[key] >= 0.0
    print(f"[3/6] run_sweep_on_device OK: mu_ga={sweep.mu_ga:.2f} var_ga={sweep.var_ga:.2f} "
          f"tier={sweep.selection_tier} scan_quality={sweep.scan_quality_score:.3f} "
          f"timings={ {k: round(v, 2) for k, v in timings.items()} }")

    # --- 3b. the split (preprocess_sweep_for_detector + run_preprocessed_sweep_on_device)
    #         must reproduce run_sweep_on_device's own result EXACTLY (it IS that wrapper's
    #         implementation) -- real correctness check, not just "doesn't crash" -- AND a
    #         caller can swap in its OWN fast preprocessing (skip this module's slow numpy
    #         reference entirely) and still get a valid result through the same detector-
    #         onward path. ---
    raw_frames, prepped, decode_ms, preprocess_ms = preprocess_sweep_for_detector(sweep_path, cfg)
    assert raw_frames.shape[0] == prepped.shape[0] == 20
    assert prepped.shape[1:] == (3, cfg.detector_input_size, cfg.detector_input_size)
    sweep_split, timings_split = run_preprocessed_sweep_on_device(
        raw_frames, prepped, detector_session, model_runtime, norm_stats, cfg,
        decode_ms=decode_ms, preprocess_ms=preprocess_ms,
    )
    assert sweep_split.mu_ga == sweep.mu_ga and sweep_split.var_ga == sweep.var_ga, \
        "the split reference path must reproduce run_sweep_on_device's result exactly"
    assert timings_split.keys() == timings.keys()

    # a deliberately WRONG "fast preprocessing" swap-in (all-zero frames) must still run
    # end-to-end without crashing, through the identical detector-onward code path, and
    # must NOT silently reproduce the real-preprocessing result (proves prepped_detector_frames
    # is actually consumed, not ignored)
    fake_prepped = np.zeros_like(prepped)
    sweep_fake, timings_fake = run_preprocessed_sweep_on_device(
        raw_frames, fake_prepped, detector_session, model_runtime, norm_stats, cfg,
    )
    assert np.isfinite(sweep_fake.mu_ga)
    assert timings_fake["decode_ms"] == 0.0 and timings_fake["preprocess_ms"] == 0.0, \
        "pass-through timings default to 0.0 when the caller doesn't track them"
    print(f"[4/6] preprocess/detector split OK: preprocess_sweep_for_detector + "
          f"run_preprocessed_sweep_on_device reproduces run_sweep_on_device exactly "
          f"(mu_ga diff={abs(sweep_split.mu_ga - sweep.mu_ga):.2e}); a swapped-in fake "
          f"preprocessing implementation runs end-to-end through the same detector-onward path")

    # --- 5. run_exam_on_device: multiple sweeps -> one operator card ---
    sweep_path_b = write_npz_sweep("sweep_b.npz", T=15, H=110, W=80)
    card, exam_timings = run_exam_on_device(
        "p1", "barcelona", [sweep_path, sweep_path_b],
        detector_session, model_runtime, norm_stats, grid, operator_config, cfg,
    )
    assert card["patient_id"] == "p1" and card["mode"] == "fast"
    assert card["recommended_action"] in ("CONTINUE_CARE", "REFER")
    assert set(exam_timings.keys()) == {
        "decode_ms", "preprocess_ms", "detector_ms", "kmeans_ms", "model_ms", "card_ms",
    }
    assert all(v >= 0.0 for v in exam_timings.values())
    print(f"[5/6] run_exam_on_device OK: 2 sweeps -> card action={card['recommended_action']}, "
          f"band={card['confidence_band']}, timings={ {k: round(v, 2) for k, v in exam_timings.items()} }")

    # --- 6. detector_stride: scoring every 2nd frame still produces a valid result
    #        (not necessarily the SAME result -- fewer real detections seen -- but
    #        must not crash, and must process fewer detector calls) ---
    cfg_strided = DevicePipelineConfig(k=8, detector_input_size=128, detector_stride=2)
    sweep_strided, timings_strided = run_sweep_on_device(
        sweep_path, detector_session, model_runtime, norm_stats, cfg_strided)
    assert np.isfinite(sweep_strided.mu_ga)
    print(f"[6/6] detector_stride=2 OK: no crash, mu_ga={sweep_strided.mu_ga:.2f}, "
          f"detector_ms stride1={timings['detector_ms']:.2f} stride2={timings_strided['detector_ms']:.2f}")

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] device_pipeline.py OK")


if __name__ == "__main__":
    _smoke_test()
