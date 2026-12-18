
"""Shared NumPy inference interface for the placenta frame selector.

Input: grayscale uint8 frames, shape (T, H, W), values 0-255.
Scores are candidate-ranking signals, not clinical probabilities.
"""

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

def resize_batch(gray_frames, backend):
    if backend == 'torch':
        try:
            import torch
            import torch.nn.functional as F
        except ImportError as exc:
            raise RuntimeError('Install torch for exact training resize, or pass --resize-backend opencv') from exc
        a = np.stack(gray_frames, axis=0)
        x = torch.from_numpy(a).unsqueeze(1).float().div_(255.0)
        x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False, antialias=True)
        return x.contiguous().numpy()
    a = np.stack([cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA) for im in gray_frames])
    return np.ascontiguousarray(a[:, None].astype(np.float32) / 255.0)


def smooth_scores(scores, window):
    if window == 1:
        return scores.copy()
    radius = window // 2
    padded = np.pad(scores, (radius, radius), mode='edge')
    return np.convolve(padded, np.ones(window, dtype=np.float64) / window, mode='valid')


def choose_candidates(scores, k, min_gap):
    order = np.argsort(-scores, kind='stable')
    chosen = []
    for i in order:
        i = int(i)
        if all(abs(i - prev) >= min_gap for prev in chosen):
            chosen.append(i)
            if len(chosen) >= k:
                break
    return chosen



DEFAULT_ONNX = Path(__file__).with_name(
    "selector_official_holdout_v1.onnx"
)


class PlacentaFrameSelector:
    def __init__(
        self,
        onnx_path=DEFAULT_ONNX,
        provider="cpu",
        batch_size=32,
        resize_backend="torch",
    ):
        self.onnx_path = Path(onnx_path)
        self.batch_size = batch_size
        self.resize_backend = resize_backend

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        if resize_backend not in ("torch", "opencv"):
            raise ValueError("Invalid resize_backend")

        if provider not in ("cpu", "cuda"):
            raise ValueError("Invalid provider")

        if not self.onnx_path.is_file():
            raise FileNotFoundError(self.onnx_path)

        available = ort.get_available_providers()
        if provider == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError(
                f"CUDAExecutionProvider unavailable: {available}"
            )

        providers = (
            ["CPUExecutionProvider"]
            if provider == "cpu"
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        )

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            providers=providers,
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or len(outputs) < 1:
            raise RuntimeError("Unexpected ONNX model interface")

        self.input_name = inputs[0].name
        self.output_name = outputs[0].name

    def predict_frames(
        self,
        frames: np.ndarray,
        smooth_window=5,
        top_k=16,
        min_gap=10,
    ) -> dict:
        """Run shared inference on grayscale uint8 NumPy frames."""

        if not isinstance(frames, np.ndarray):
            raise TypeError("frames must be a NumPy ndarray")

        if frames.ndim != 3:
            raise ValueError(
                f"Expected (T,H,W), got {frames.shape}"
            )

        if frames.dtype != np.uint8:
            raise TypeError(
                f"Expected uint8, got {frames.dtype}"
            )

        if frames.shape[0] == 0 or any(
            d == 0 for d in frames.shape[1:]
        ):
            raise ValueError("Frames must have nonzero dimensions")

        if smooth_window < 1 or smooth_window % 2 == 0:
            raise ValueError("smooth_window must be a positive odd integer")

        if top_k < 1 or min_gap < 1:
            raise ValueError("top_k and min_gap must be >= 1")

        raw_batches = []

        for start in range(0, len(frames), self.batch_size):
            batch = frames[start:start + self.batch_size]

            x = resize_batch(
                list(batch),
                self.resize_backend,
            )

            y = np.asarray(
                self.session.run(
                    [self.output_name],
                    {self.input_name: x},
                )[0]
            ).reshape(-1)

            if len(y) != len(batch):
                raise RuntimeError("ONNX output length mismatch")

            raw_batches.append(y.astype(np.float64))

        raw_scores = np.concatenate(raw_batches)

        if not np.isfinite(raw_scores).all():
            raise RuntimeError("Non-finite ONNX scores")

        if np.any(
            (raw_scores < -1e-4) |
            (raw_scores > 1.0001)
        ):
            raise RuntimeError("Unexpected ONNX score range")

        smoothed_scores = smooth_scores(
            raw_scores,
            smooth_window,
        )

        candidate_indices = choose_candidates(
            smoothed_scores,
            top_k,
            min_gap,
        )

        best_raw_idx = int(np.argmax(raw_scores))
        best_smoothed_idx = int(np.argmax(smoothed_scores))

        return {
            "raw_scores": raw_scores,
            "smoothed_scores": smoothed_scores,
            "best_raw_frame_idx": best_raw_idx,
            "best_raw_score": float(raw_scores[best_raw_idx]),
            "best_smoothed_frame_idx": best_smoothed_idx,
            "best_smoothed_score": float(
                smoothed_scores[best_smoothed_idx]
            ),
            "candidate_indices": candidate_indices,
            "smooth_window": smooth_window,
            "min_gap": min_gap,
        }


def predict_frames(
    frames: np.ndarray,
    onnx_path=DEFAULT_ONNX,
    smooth_window=5,
    top_k=16,
    min_gap=10,
    batch_size=32,
    resize_backend="torch",
    provider="cpu",
) -> dict:
    """Convenience API for a single sweep.

    For multiple sweeps, reuse PlacentaFrameSelector to avoid
    loading the ONNX model repeatedly.
    """
    selector = PlacentaFrameSelector(
        onnx_path=onnx_path,
        provider=provider,
        batch_size=batch_size,
        resize_backend=resize_backend,
    )
    return selector.predict_frames(
        frames,
        smooth_window=smooth_window,
        top_k=top_k,
        min_gap=min_gap,
    )
