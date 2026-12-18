"""MobileFetalCLIP image encoder via onnxruntime (no PyTorch). Same ONNX file as v0.1 / v0.2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime

from .preprocess import preprocess_batch


class OnnxEncoder:
    def __init__(self, onnx_path: Path, providers: list[str] | None = None, batch_size: int = 32):
        # GPU on the device: providers=["CUDAExecutionProvider", "CPUExecutionProvider"] (or TensorRT first)
        self.sess = onnxruntime.InferenceSession(str(onnx_path), providers=providers or ["CPUExecutionProvider"])
        self.batch_size = batch_size

    def encode(self, frames: np.ndarray) -> np.ndarray:
        """Grayscale uint8 frames [N, H, W] -> L2-normalised embeddings [N, 512] (float32)."""
        out = []
        for i in range(0, len(frames), self.batch_size):
            e = self.sess.run(["embeddings"], {"images": preprocess_batch(frames[i:i + self.batch_size])})[0]
            out.append((e / np.linalg.norm(e, axis=1, keepdims=True)).astype(np.float32))
        return np.concatenate(out) if out else np.zeros((0, 512), np.float32)
