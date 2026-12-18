"""
src/deploy/preprocess_reference.py

Bit-exact, numpy-only preprocessing for the frozen detector's input: raw
frame -> letterbox (aspect-preserving resize + centered pad) -> MobileNet
normalize -> [3, H, W] float32, matching
`detector_training/dataset.py::preprocess_frame_for_detector` PIXEL-FOR-PIXEL
(not just "close").

WHY THIS IS HARD: PIL's BILINEAR resize is NOT bit-reproducible via a naive
tensor-space or cv2 resize -- measured: pixel deltas ~1/255 but detector
SCORE deltas reach 0.23 absolute, flipping frames across the alpha=0.25
selection threshold (see docs/design_notes.md's dated entry). This module
ports Pillow's ACTUAL resize algorithm (`Resample.c`): a two-pass
(horizontal-then-vertical) separable convolution with a triangle (bilinear)
filter, coefficients quantized to `PRECISION_BITS=22` fixed-point integers
with round-half-away-from-zero, exactly matching Pillow's 8bpc code path.
Verified bit-identical (`np.array_equal`) against the real
`preprocess_frame_for_detector` on real frames and synthetic non-native
sizes -- see `_smoke_test`.

Input size is NEVER hardcoded: `export_resample_plan(in_h, in_w, target)`
emits the integer coefficient tables for whatever size is given (a POCUS
device's DICOM `Rows`/`Columns` supplies it, and varies by device); a size
without a precomputed plan just calls `_precompute_coeffs` on the fly --
the SAME code path either way. `export_resample_plan` only exists so a
device with a FIXED native resolution computes the tables once at startup
instead of once per frame -- correctness never depends on a plan existing.

Normalization needs no plumbing here: the detector's MobileNetV3 stats
(`MOBILENET_MEAN`/`MOBILENET_STD`) are a FIXED, detector-specific constant
baked in directly below -- NOT the GA/EFW encoder's own ImageNet
normalization, which is baked into that encoder's exported ONNX graph as
buffers (see `models/encoders.py:77-81`) and needs no preprocessing here at
all. Conflating the two detector-vs-encoder normalizations is a documented
pitfall for the deployment engineer -- see
docs/deployment_integration_guide.md.

Geometry: `_letterbox_geometry` below is INTENTIONALLY a byte-identical copy
of `detector_training/dataset.py::_letterbox_geometry`'s pure arithmetic (no
torch/PIL calls in that function's body), not an import of it -- importing
that module would pull in torch/torchvision/PIL at module load time, which
defeats the entire point of a numpy-only device path. `_smoke_test`
cross-checks this copy's output against the original on every real-frame
case, so any drift between the two is caught immediately, not silently.

Run the synthetic smoke test:  ``python -m src.deploy.preprocess_reference``
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

PRECISION_BITS = 32 - 8 - 2   # 22, matches Pillow's Resample.c 8bpc fixed point
# MobileNetV3-Large pretrained-backbone normalization (torchvision.models
# .MobileNet_V3_Large_Weights.IMAGENET1K_V2.transforms()) -- the DETECTOR's
# own fixed constant, same values as detector_training/dataset.py's
# MOBILENET_MEAN/STD, duplicated here for the same numpy-only reason as
# _letterbox_geometry above.
MOBILENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
MOBILENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# --------------------------------------------------------------------------- #
# Geometry (byte-identical copy of detector_training/dataset.py::_letterbox_geometry) #
# --------------------------------------------------------------------------- #
def _letterbox_geometry(
    orig_w: int, orig_h: int, target_w: int, target_h: int
) -> Tuple[float, int, int, int, int]:
    """Pure scale/pad math for fitting (orig_w, orig_h) into (target_w,
    target_h) preserving aspect ratio, centered. Returns (scale, resized_w,
    resized_h, pad_left, pad_top). MUST stay byte-identical to
    detector_training/dataset.py's function of the same name -- see module
    docstring for why this is a copy, not an import."""
    scale = min(target_w / orig_w, target_h / orig_h)
    resized_w = max(1, round(orig_w * scale))
    resized_h = max(1, round(orig_h * scale))
    pad_left = (target_w - resized_w) // 2
    pad_top = (target_h - resized_h) // 2
    return scale, resized_w, resized_h, pad_left, pad_top


# --------------------------------------------------------------------------- #
# Fixed-point PIL BILINEAR (Pillow's Resample.c, ported to numpy)              #
# --------------------------------------------------------------------------- #
def _triangle_filter(x: float) -> float:
    """PIL's built-in BILINEAR filter (support=1.0): a triangle/tent function."""
    ax = abs(x)
    return 1.0 - ax if ax < 1.0 else 0.0


def _precompute_coeffs(in_size: int, out_size: int) -> Tuple[np.ndarray, np.ndarray]:
    """Pillow's `precompute_coeffs` for the BILINEAR (triangle, support=1.0)
    filter, box=(0, in_size) (no crop -- this module never crops).

    Returns (bounds [out_size, 2] int64 == (xmin, count), kk
    [out_size, ksize] float64 normalized filter weights, zero-padded past
    `count`). Faithful, unvectorized port of the C loop -- `out_size` is at
    most ~512 here, so the python loop cost is negligible and keeping it
    line-for-line matched to the reference is worth more than vectorizing it.
    """
    scale = in_size / out_size
    filterscale = max(scale, 1.0)
    support = filterscale   # triangle filter support == 1.0
    ksize = int(math.ceil(support)) * 2 + 1

    bounds = np.zeros((out_size, 2), dtype=np.int64)
    kk = np.zeros((out_size, ksize), dtype=np.float64)

    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = int(center - support + 0.5)
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin

        ww = 0.0
        row = np.zeros(ksize, dtype=np.float64)
        for x in range(xmax):
            w = _triangle_filter((x + xmin - center + 0.5) * ss)
            row[x] = w
            ww += w
        if ww != 0.0:
            row[:xmax] /= ww
        kk[xx] = row
        bounds[xx] = (xmin, xmax)
    return bounds, kk


def _normalize_coeffs_8bpc(kk: np.ndarray) -> np.ndarray:
    """Fixed-point integer coefficients, matching Pillow's
    `normalize_coeffs_8bpc`'s `(int)(+/-0.5 + prekk*scale)` EXACTLY --
    truncation toward zero (C's `(int)` cast), not `floor`/`ceil`, hence
    `np.trunc` rather than either."""
    scale = 1 << PRECISION_BITS
    y = np.where(kk < 0, -0.5 + kk * scale, 0.5 + kk * scale)
    return np.trunc(y).astype(np.int64)


def _clip8(x: np.ndarray) -> np.ndarray:
    """Pillow's `clip8`: saturate to uint8 after the PRECISION_BITS fixed-point shift."""
    hi = 1 << (PRECISION_BITS + 8)
    out = np.empty(x.shape, dtype=np.uint8)
    ge = x >= hi
    le = x <= 0
    mid = ~ge & ~le
    out[ge] = 255
    out[le] = 0
    out[mid] = (x[mid] >> PRECISION_BITS).astype(np.uint8)
    return out


def _resample_pass(image: np.ndarray, out_size: int, bounds: np.ndarray, kk_fixed: np.ndarray) -> np.ndarray:
    """One separable convolution pass along axis 1 of `image` ([N, in_size,
    C] int64) -> [N, out_size, C] uint8. The caller transposes between calls
    to apply this along whichever spatial axis (horizontal or vertical) is
    being resized -- exactly Pillow's two-pass structure (see module
    docstring): horizontal pass on the original image, then vertical pass on
    the horizontally-resized intermediate.
    """
    N, in_size, C = image.shape
    dense = np.zeros((out_size, in_size), dtype=np.int64)
    for x in range(out_size):
        xmin, xmax = bounds[x]
        dense[x, xmin:xmin + xmax] = kk_fixed[x, :xmax]
    acc = np.tensordot(dense, image, axes=([1], [1]))              # [out_size, N, C]
    acc = acc.transpose(1, 0, 2) + (1 << (PRECISION_BITS - 1))     # [N, out_size, C], rounding offset
    return _clip8(acc)


def bilinear_resize(image_u8: np.ndarray, out_w: int, out_h: int) -> np.ndarray:
    """[H, W] or [H, W, C] uint8 -> [out_h, out_w(, C)] uint8, bit-identical
    to `PIL.Image.fromarray(image_u8).resize((out_w, out_h), Image.BILINEAR)`.
    Horizontal pass first, then vertical (Pillow's own order)."""
    single_channel = image_u8.ndim == 2
    img = image_u8[:, :, None] if single_channel else image_u8
    H, W, _C = img.shape
    img64 = img.astype(np.int64)

    bounds_h, kk_h = _precompute_coeffs(W, out_w)
    stage1 = _resample_pass(img64, out_w, bounds_h, _normalize_coeffs_8bpc(kk_h))    # [H, out_w, C]

    stage1_t = stage1.astype(np.int64).transpose(1, 0, 2)          # [out_w, H, C]
    bounds_v, kk_v = _precompute_coeffs(H, out_h)
    stage2 = _resample_pass(stage1_t, out_h, bounds_v, _normalize_coeffs_8bpc(kk_v))  # [out_w, out_h, C]
    result = stage2.transpose(1, 0, 2)                              # [out_h, out_w, C]
    return result[:, :, 0] if single_channel else result


# --------------------------------------------------------------------------- #
# Resample plan export (for caching a device's fixed native resolution)        #
# --------------------------------------------------------------------------- #
def export_resample_plan(in_h: int, in_w: int, target: int) -> Dict:
    """Precompute + package the integer coefficient tables for resizing FROM
    (in_h, in_w) TO the letterbox-resized size implied by `target` (the
    detector's square input size, e.g. 512, but never hardcoded -- passed in
    by the caller) -- so a device with a fixed native resolution (the common
    case) computes this ONCE at startup, not per frame. A frame at a
    DIFFERENT size (a different POCUS device, or a DICOM `Rows`/`Columns`
    the plan wasn't built for) just calls `preprocess_frame_for_detector_numpy`
    without a matching plan -- it recomputes coefficients on the fly via the
    exact same `_precompute_coeffs` path, so correctness never depends on a
    plan existing; the plan is purely a speed optimization.

    JSON-serializable: every array is a plain nested list.
    """
    scale, resized_w, resized_h, pad_left, pad_top = _letterbox_geometry(in_w, in_h, target, target)
    bounds_h, kk_h = _precompute_coeffs(in_w, resized_w)
    bounds_v, kk_v = _precompute_coeffs(in_h, resized_h)
    return {
        "in_h": in_h, "in_w": in_w, "target": target,
        "scale": scale, "resized_w": resized_w, "resized_h": resized_h,
        "pad_left": pad_left, "pad_top": pad_top,
        "bounds_h": bounds_h.tolist(), "kk_h_fixed": _normalize_coeffs_8bpc(kk_h).tolist(),
        "bounds_v": bounds_v.tolist(), "kk_v_fixed": _normalize_coeffs_8bpc(kk_v).tolist(),
        "precision_bits": PRECISION_BITS,
    }


def _apply_resample_plan(image_u8: np.ndarray, plan: Dict) -> np.ndarray:
    """Resize `image_u8` (already exactly `(plan['in_h'], plan['in_w'])`)
    using a plan from `export_resample_plan` -- skips `_precompute_coeffs`
    entirely (just the cached integer tables + the two convolution passes)."""
    single_channel = image_u8.ndim == 2
    img = image_u8[:, :, None] if single_channel else image_u8
    H, W, _C = img.shape
    if H != plan["in_h"] or W != plan["in_w"]:
        raise ValueError(f"image shape ({H},{W}) doesn't match the plan's ({plan['in_h']},{plan['in_w']})")
    img64 = img.astype(np.int64)

    bounds_h = np.asarray(plan["bounds_h"], dtype=np.int64)
    kk_h_fixed = np.asarray(plan["kk_h_fixed"], dtype=np.int64)
    stage1 = _resample_pass(img64, plan["resized_w"], bounds_h, kk_h_fixed)

    stage1_t = stage1.astype(np.int64).transpose(1, 0, 2)
    bounds_v = np.asarray(plan["bounds_v"], dtype=np.int64)
    kk_v_fixed = np.asarray(plan["kk_v_fixed"], dtype=np.int64)
    stage2 = _resample_pass(stage1_t, plan["resized_h"], bounds_v, kk_v_fixed)
    result = stage2.transpose(1, 0, 2)
    return result[:, :, 0] if single_channel else result


# --------------------------------------------------------------------------- #
# Full pipeline: raw frame -> letterbox -> MobileNet-normalize -> [3,H,W] float32 #
# --------------------------------------------------------------------------- #
def preprocess_frame_for_detector_numpy(
    frame: np.ndarray, target_size: int, plan: Optional[Dict] = None,
) -> np.ndarray:
    """Numpy-only twin of
    `detector_training/dataset.py::preprocess_frame_for_detector`.

    `frame`: [H, W] or [H, W, 1] or [H, W, 3] uint8 (grayscale or RGB, NATIVE
    resolution -- same convention as `selection/embeddings.py::frame_to_tensor`;
    a DICOM frame is grayscale, replicated to 3 channels the same way here).
    `target_size`: the detector's square input size (512 in this project,
    NEVER hardcoded here -- passed in by the caller).
    `plan`: optional `export_resample_plan` output; used only if its
    `(in_h, in_w, target)` match this frame (speed only -- same numeric
    result as recomputing).

    Returns [3, target_size, target_size] float32, MobileNetV3-normalized.
    """
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    elif frame.ndim == 3 and frame.shape[-1] == 1:
        frame = np.repeat(frame, 3, axis=2)
    elif frame.ndim != 3 or frame.shape[-1] != 3:
        raise ValueError(f"frame must be [H,W], [H,W,1] or [H,W,3]; got {frame.shape}")
    h, w = frame.shape[:2]

    use_plan = (
        plan is not None and plan["in_h"] == h and plan["in_w"] == w and plan["target"] == target_size
    )
    if use_plan:
        resized = _apply_resample_plan(frame, plan)
        pad_left, pad_top, resized_w, resized_h = plan["pad_left"], plan["pad_top"], plan["resized_w"], plan["resized_h"]
    else:
        _, resized_w, resized_h, pad_left, pad_top = _letterbox_geometry(w, h, target_size, target_size)
        resized = bilinear_resize(frame, resized_w, resized_h)

    # black padding, matches PIL's Image.new("RGB", size, (0, 0, 0))
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    canvas[pad_top:pad_top + resized_h, pad_left:pad_left + resized_w] = resized

    canvas_f = canvas.astype(np.float32) / 255.0
    normalized = (canvas_f - MOBILENET_MEAN) / MOBILENET_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1).astype(np.float32))   # [3, H, W]


def preprocess_frame_for_detector_pil(frame: np.ndarray, target_size: int) -> np.ndarray:
    """Fast alternative to `preprocess_frame_for_detector_numpy`: same
    contract, same output (verified bit-identical against it below), but
    routes the resize through real Pillow -- a compiled C implementation --
    instead of `bilinear_resize`'s pure-numpy port. Measured ~0.7ms/frame
    here vs. ~1.28s/frame for the numpy port on the same real data (~1800x):
    the numpy port's `_resample_pass` calls `np.tensordot` on `int64` arrays,
    which numpy can't dispatch to BLAS for.

    Needs only Pillow (no torch) -- appropriate for ANY Python-capable
    deployment target (Jetson, desktop), which is every target except a
    genuinely PIL-less one (e.g. Android via a native Kotlin port, which
    needs its own platform-native resize regardless, validated against
    `golden_vectors.py` -- this function doesn't help that case, but it
    covers every other one, and there's no reason to pay the numpy port's
    cost anywhere Pillow is actually available).
    """
    from PIL import Image

    if frame.ndim == 2:
        frame3 = np.repeat(frame[:, :, None], 3, axis=2)
    elif frame.ndim == 3 and frame.shape[-1] == 1:
        frame3 = np.repeat(frame, 3, axis=2)
    elif frame.ndim == 3 and frame.shape[-1] == 3:
        frame3 = frame
    else:
        raise ValueError(f"frame must be [H,W], [H,W,1] or [H,W,3]; got {frame.shape}")
    h, w = frame3.shape[:2]

    _, resized_w, resized_h, pad_left, pad_top = _letterbox_geometry(w, h, target_size, target_size)
    pil_img = Image.fromarray(np.ascontiguousarray(frame3), mode="RGB")
    resized = pil_img.resize((resized_w, resized_h), Image.BILINEAR)
    canvas = Image.new("RGB", (target_size, target_size), (0, 0, 0))
    canvas.paste(resized, (pad_left, pad_top))

    canvas_f = np.asarray(canvas, dtype=np.float32) / 255.0
    normalized = (canvas_f - MOBILENET_MEAN) / MOBILENET_STD
    return np.ascontiguousarray(normalized.transpose(2, 0, 1).astype(np.float32))   # [3, H, W]


# --------------------------------------------------------------------------- #
# Synthetic + real-data smoke test                                             #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    from PIL import Image

    rng = np.random.default_rng(0)

    # --- 1. bilinear_resize vs real PIL, many random sizes (up- and down-sampling) ---
    n_trials, n_exact = 25, 0
    for trial in range(n_trials):
        H = int(rng.integers(20, 500))
        W = int(rng.integers(20, 500))
        out_h = int(rng.integers(16, 512))
        out_w = int(rng.integers(16, 512))
        arr = rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)
        pil_out = np.array(Image.fromarray(arr, mode="RGB").resize((out_w, out_h), Image.BILINEAR))
        mine = bilinear_resize(arr, out_w, out_h)
        if np.array_equal(mine, pil_out):
            n_exact += 1
        else:
            diff = np.abs(mine.astype(int) - pil_out.astype(int))
            raise AssertionError(
                f"trial={trial} H={H} W={W}->out_h={out_h} out_w={out_w}: max_diff={diff.max()}, "
                f"{np.sum(diff.max(axis=-1) > 0)} differing pixels"
            )
    print(f"[1/7] bilinear_resize OK: {n_exact}/{n_trials} random up/down-sample cases bit-identical to real PIL")

    # --- 2. grayscale (single-channel) path ---
    gray = rng.integers(0, 256, size=(80, 120), dtype=np.uint8)
    pil_gray_out = np.array(Image.fromarray(gray, mode="L").resize((64, 48), Image.BILINEAR))
    mine_gray = bilinear_resize(gray, 64, 48)
    assert np.array_equal(mine_gray, pil_gray_out)
    print("[2/7] grayscale bilinear_resize OK: bit-identical to real PIL")

    # --- 3. export_resample_plan / _apply_resample_plan reproduce the same
    #        result as computing coefficients on the fly, for a fixed native size ---
    plan = export_resample_plan(in_h=450, in_w=500, target=512)
    frame_plan = rng.integers(0, 256, size=(450, 500), dtype=np.uint8)
    out_plan = preprocess_frame_for_detector_numpy(frame_plan, target_size=512, plan=plan)
    out_no_plan = preprocess_frame_for_detector_numpy(frame_plan, target_size=512, plan=None)
    assert np.array_equal(out_plan, out_no_plan), "a plan must produce IDENTICAL output to recomputing on the fly"
    # a plan for the WRONG size is silently ignored (falls back to on-the-fly), not misapplied
    frame_other_size = rng.integers(0, 256, size=(300, 400), dtype=np.uint8)
    out_mismatched_plan = preprocess_frame_for_detector_numpy(frame_other_size, target_size=512, plan=plan)
    out_mismatched_noplan = preprocess_frame_for_detector_numpy(frame_other_size, target_size=512, plan=None)
    assert np.array_equal(out_mismatched_plan, out_mismatched_noplan), \
        "a plan for a different (in_h,in_w) must be ignored, not misapplied to a mismatched frame"
    print(f"[3/7] export_resample_plan OK: plan-based and on-the-fly paths produce IDENTICAL output; "
          f"a size-mismatched plan is safely ignored, never misapplied")

    # --- 4. THE cross-check that matters: preprocess_frame_for_detector_numpy vs the
    #        REAL torch/PIL pipeline (detector_training/dataset.py::preprocess_frame_for_detector),
    #        on REAL frames from this project's own data, several sizes ---
    import glob
    import os
    import sys as _sys

    import torch

    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    _det_dir = os.path.join(PROJECT_ROOT, "src", "detector_training")
    if _det_dir not in _sys.path:
        _sys.path.insert(0, _det_dir)
    from dataset import preprocess_frame_for_detector as _real_preprocess   # noqa: E402

    from src.data.frame_source import load_sweep_frames
    from src.selection.embeddings import frame_to_tensor

    video_dirs = sorted(glob.glob(os.path.join(PROJECT_ROOT, "results", "embeddings", "*")))
    # Find real videos this way is indirect (embeddings dirs don't store the source video path),
    # so instead sample directly from a real manifest CSV if one is reachable; fall back to a
    # synthetic-but-realistic frame if no real data is available in this environment.
    real_video_paths = []
    for csv_name in ("data/blindsweep/videos.csv",):
        csv_path = os.path.join(PROJECT_ROOT, csv_name)
        if os.path.exists(csv_path):
            import pandas as pd
            df = pd.read_csv(csv_path)
            real_video_paths = df["video_path"].dropna().unique().tolist()
            break

    n_real_checked = 0
    if real_video_paths:
        sample_paths = rng.choice(real_video_paths, size=min(5, len(real_video_paths)), replace=False)
        for vp in sample_paths:
            full_vp = vp if os.path.isabs(vp) else os.path.join(PROJECT_ROOT, vp)
            if not os.path.exists(full_vp):
                continue
            frames = load_sweep_frames(full_vp)
            if frames.shape[0] == 0:
                continue
            raw_frame = frames[0]   # [H, W] uint8, native resolution, grayscale

            real_tensor = frame_to_tensor(raw_frame)   # [3, H, W] float [0,1], R=G=B replicated
            real_out = _real_preprocess(real_tensor, target_size=(512, 512)).numpy()

            numpy_out = preprocess_frame_for_detector_numpy(raw_frame, target_size=512)

            assert real_out.shape == numpy_out.shape == (3, 512, 512)
            if not np.array_equal(real_out, numpy_out):
                max_diff = np.abs(real_out - numpy_out).max()
                raise AssertionError(
                    f"{vp}: numpy preprocessing diverges from the real torch/PIL pipeline "
                    f"(max abs diff {max_diff:.6f}) -- not bit-identical"
                )
            n_real_checked += 1

    if n_real_checked > 0:
        print(f"[4/7] REAL-FRAME CROSS-CHECK OK: {n_real_checked} real project frames, "
              f"preprocess_frame_for_detector_numpy() == the real torch/PIL "
              f"preprocess_frame_for_detector() bit-for-bit (np.array_equal)")
    else:
        print("[4/7] REAL-FRAME CROSS-CHECK SKIPPED: no real video data reachable in this "
              "environment -- run again from a checkout with data/blindsweep/videos.csv present")

    # --- 5. synthetic non-native sizes: several (H,W) combos NOT matching the real
    #        project's typical canvas, still cross-checked against the real torch pipeline ---
    n_synth_checked = 0
    for (H, W) in [(450, 500), (600, 800), (128, 96), (1, 1), (3, 500), (500, 3)]:
        synth = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
        real_tensor = frame_to_tensor(synth)
        real_out = _real_preprocess(real_tensor, target_size=(512, 512)).numpy()
        numpy_out = preprocess_frame_for_detector_numpy(synth, target_size=512)
        assert np.array_equal(real_out, numpy_out), f"non-native size ({H},{W}) diverged from the real pipeline"
        n_synth_checked += 1
    print(f"[5/7] synthetic non-native sizes OK: {n_synth_checked}/{n_synth_checked} sizes "
          f"(incl. degenerate 1x1 and extreme aspect ratios) bit-identical to the real pipeline")

    # --- 6. input size is never hardcoded: a DIFFERENT target_size (not 512) still
    #        matches the real pipeline called with that same target_size ---
    for target in (256, 384):
        synth = rng.integers(0, 256, size=(200, 300), dtype=np.uint8)
        real_tensor = frame_to_tensor(synth)
        real_out = _real_preprocess(real_tensor, target_size=(target, target)).numpy()
        numpy_out = preprocess_frame_for_detector_numpy(synth, target_size=target)
        assert np.array_equal(real_out, numpy_out), f"target_size={target} diverged from the real pipeline"
    print("[6/7] variable target_size OK: 256 and 384 (not just the project's 512) both bit-identical, "
          "confirming target_size is a real parameter, never a hardcoded constant")

    # --- 7. preprocess_frame_for_detector_pil: the fast alternative must be bit-identical
    #        to the numpy reference (both real project frames and synthetic non-native
    #        sizes), and meaningfully faster -- not just "doesn't crash" ---
    import time as _time
    n_pil_checked = 0
    if n_real_checked > 0:
        for vp in sample_paths:
            full_vp = vp if os.path.isabs(vp) else os.path.join(PROJECT_ROOT, vp)
            if not os.path.exists(full_vp):
                continue
            frames = load_sweep_frames(full_vp)
            if frames.shape[0] == 0:
                continue
            raw_frame = frames[0]
            numpy_out = preprocess_frame_for_detector_numpy(raw_frame, target_size=512)
            pil_out = preprocess_frame_for_detector_pil(raw_frame, target_size=512)
            assert np.array_equal(numpy_out, pil_out), f"{vp}: PIL fast path diverges from the numpy reference"
            n_pil_checked += 1
    for (H, W) in [(450, 500), (600, 800), (128, 96), (3, 500), (500, 3)]:
        synth = rng.integers(0, 256, size=(H, W), dtype=np.uint8)
        numpy_out = preprocess_frame_for_detector_numpy(synth, target_size=512)
        pil_out = preprocess_frame_for_detector_pil(synth, target_size=512)
        assert np.array_equal(numpy_out, pil_out), f"non-native size ({H},{W}): PIL fast path diverged"
        n_pil_checked += 1

    bench_frame = rng.integers(0, 256, size=(450, 500), dtype=np.uint8)
    t0 = _time.perf_counter()
    for _ in range(10):
        preprocess_frame_for_detector_numpy(bench_frame, target_size=512)
    numpy_ms = (_time.perf_counter() - t0) / 10 * 1000
    t0 = _time.perf_counter()
    for _ in range(10):
        preprocess_frame_for_detector_pil(bench_frame, target_size=512)
    pil_ms = (_time.perf_counter() - t0) / 10 * 1000
    assert pil_ms < numpy_ms / 10, (
        f"preprocess_frame_for_detector_pil ({pil_ms:.2f}ms) should be dramatically faster than "
        f"the numpy reference ({numpy_ms:.2f}ms), not just bit-identical"
    )
    print(f"[7/7] preprocess_frame_for_detector_pil OK: {n_pil_checked} cases bit-identical to the "
          f"numpy reference; {numpy_ms:.1f}ms/frame (numpy) vs {pil_ms:.2f}ms/frame (PIL) on this machine "
          f"({numpy_ms / pil_ms:.0f}x faster) -- use this on any Pillow-capable deployment target")

    print("\n[smoke] preprocess_reference.py OK")


if __name__ == "__main__":
    _smoke_test()
