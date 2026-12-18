"""Placenta frame selector: scores every frame of a sweep and picks candidate frames. Torch-free.

Input: grayscale uint8 frames, shape (T, H, W), values 0-255 (OpenCV decode, BGR -> gray).
Scores are candidate-ranking signals, not clinical probabilities.

Changes from the original selector_core.py:
  - resize_batch(): the "torch" backend (F.interpolate, bilinear, antialias) is replaced by "pil",
    Pillow's bilinear resize on the float image. Both give the same pixels to ~1e-5 on the 0-1 scale
    (tools/compare_resize.py). "torch" is still accepted as a name, as an alias of "pil", so old
    configuration values keep working; torch itself is never imported.
  - Everything else (smoothing, candidate choice, ONNX session, checks) is unchanged.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

RESIZE_BACKENDS = ("pil", "torch", "opencv")   # "torch" = alias of "pil" (same result, no torch)
SELECTOR_SIZE = 224


def resize_batch(gray_frames, backend):
    """List of uint8 [H, W] frames -> float32 [N, 1, 224, 224] in 0-1."""
    if backend in ("pil", "torch"):
        out = np.empty((len(gray_frames), 1, SELECTOR_SIZE, SELECTOR_SIZE), np.float32)
        for i, gray in enumerate(gray_frames):
            image = Image.fromarray(np.asarray(gray, dtype=np.float32) / 255.0)   # mode "F": no 8-bit rounding
            out[i, 0] = np.asarray(image.resize((SELECTOR_SIZE, SELECTOR_SIZE), Image.BILINEAR), dtype=np.float32)
        return out
    if backend == "opencv":   # lightweight approximation; differs at sharp edges, NOT what the model was trained on
        a = np.stack([cv2.resize(im, (SELECTOR_SIZE, SELECTOR_SIZE), interpolation=cv2.INTER_AREA) for im in gray_frames])
        return np.ascontiguousarray(a[:, None].astype(np.float32) / 255.0)
    raise ValueError(f"Invalid resize_backend: {backend!r}")


def smooth_scores(scores, window):
    if window == 1:
        return scores.copy()
    radius = window // 2
    padded = np.pad(scores, (radius, radius), mode="edge")
    return np.convolve(padded, np.ones(window, dtype=np.float64) / window, mode="valid")


def choose_candidates(scores, k, min_gap):
    order = np.argsort(-scores, kind="stable")
    chosen = []
    for i in order:
        i = int(i)
        if all(abs(i - prev) >= min_gap for prev in chosen):
            chosen.append(i)
            if len(chosen) >= k:
                break
    return chosen


DEFAULT_ONNX = Path(__file__).with_name("selector_official_holdout_v1.onnx")


class PlacentaFrameSelector:
    def __init__(self, onnx_path=DEFAULT_ONNX, provider="cpu", batch_size=32, resize_backend="pil"):
        self.onnx_path = Path(onnx_path)
        self.batch_size = batch_size
        self.resize_backend = resize_backend

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if resize_backend not in RESIZE_BACKENDS:
            raise ValueError(f"Invalid resize_backend: {resize_backend!r}")
        if provider not in ("cpu", "cuda"):
            raise ValueError("Invalid provider")
        if not self.onnx_path.is_file():
            raise FileNotFoundError(self.onnx_path)

        available = ort.get_available_providers()
        if provider == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError(f"CUDAExecutionProvider unavailable: {available}")
        providers = (["CPUExecutionProvider"] if provider == "cpu"
                     else ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.session = ort.InferenceSession(str(self.onnx_path), providers=providers)

        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) < 1:
            raise RuntimeError("Unexpected ONNX model interface")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def predict_frames(self, frames: np.ndarray, smooth_window=5, top_k=16, min_gap=10) -> dict:
        """Run inference on grayscale uint8 NumPy frames [T, H, W]."""
        if not isinstance(frames, np.ndarray):
            raise TypeError("frames must be a NumPy ndarray")
        if frames.ndim != 3:
            raise ValueError(f"Expected (T,H,W), got {frames.shape}")
        if frames.dtype != np.uint8:
            raise TypeError(f"Expected uint8, got {frames.dtype}")
        if frames.shape[0] == 0 or any(d == 0 for d in frames.shape[1:]):
            raise ValueError("Frames must have nonzero dimensions")
        if smooth_window < 1 or smooth_window % 2 == 0:
            raise ValueError("smooth_window must be a positive odd integer")
        if top_k < 1 or min_gap < 1:
            raise ValueError("top_k and min_gap must be >= 1")

        raw_batches = []
        for start in range(0, len(frames), self.batch_size):
            batch = frames[start:start + self.batch_size]
            x = resize_batch(list(batch), self.resize_backend)
            y = np.asarray(self.session.run([self.output_name], {self.input_name: x})[0]).reshape(-1)
            if len(y) != len(batch):
                raise RuntimeError("ONNX output length mismatch")
            raw_batches.append(y.astype(np.float64))

        raw_scores = np.concatenate(raw_batches)
        if not np.isfinite(raw_scores).all():
            raise RuntimeError("Non-finite ONNX scores")
        if np.any((raw_scores < -1e-4) | (raw_scores > 1.0001)):
            raise RuntimeError("Unexpected ONNX score range")

        smoothed_scores = smooth_scores(raw_scores, smooth_window)
        candidate_indices = choose_candidates(smoothed_scores, top_k, min_gap)
        best_raw_idx = int(np.argmax(raw_scores))
        best_smoothed_idx = int(np.argmax(smoothed_scores))
        return {
            "raw_scores": raw_scores,
            "smoothed_scores": smoothed_scores,
            "best_raw_frame_idx": best_raw_idx,
            "best_raw_score": float(raw_scores[best_raw_idx]),
            "best_smoothed_frame_idx": best_smoothed_idx,
            "best_smoothed_score": float(smoothed_scores[best_smoothed_idx]),
            "candidate_indices": candidate_indices,
            "smooth_window": smooth_window,
            "min_gap": min_gap,
        }


def predict_frames(frames: np.ndarray, onnx_path=DEFAULT_ONNX, smooth_window=5, top_k=16, min_gap=10,
                   batch_size=32, resize_backend="pil", provider="cpu") -> dict:
    """Convenience API for a single sweep. For several sweeps, reuse one PlacentaFrameSelector."""
    selector = PlacentaFrameSelector(onnx_path=onnx_path, provider=provider, batch_size=batch_size,
                                     resize_backend=resize_backend)
    return selector.predict_frames(frames, smooth_window=smooth_window, top_k=top_k, min_gap=min_gap)
