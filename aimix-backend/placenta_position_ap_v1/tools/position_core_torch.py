"""Patient-level anterior/posterior inference using an existing placenta selector.

Each sweep: grayscale uint8 ndarray [T,H,W]. Selector must expose
predict_frames(frames, smooth_window=..., top_k=..., min_gap=...).
"""
from pathlib import Path
import hashlib

import cv2
import numpy as np
import torch

from position_model import PositionMobileNetV3


class PlacentaPositionClassifier:
    def __init__(self, checkpoint_path, selector, device="cpu", verify_selector_hash=True):
        if selector is None or not hasattr(selector, "predict_frames"):
            raise TypeError("selector must provide predict_frames(frames, ...)")
        self.selector = selector
        self.device = torch.device(device)
        checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        cfg = checkpoint["model_config"]
        self.selector_cfg = checkpoint["selector_config"]
        self.frames_per_sweep = int(cfg["frames_per_sweep"])
        self.max_sweeps = int(cfg["max_sweeps"])
        self.image_size = tuple(int(x) for x in cfg["image_size"])
        self.class_mapping = checkpoint["class_mapping"]
        if self.frames_per_sweep < 1 or self.max_sweeps < 1:
            raise ValueError("Invalid checkpoint model configuration")
        if verify_selector_hash:
            onnx_path = getattr(selector, "onnx_path", None)
            if onnx_path is None:
                raise ValueError("Selector has no onnx_path; pass verify_selector_hash=False only after checking model identity")
            actual = hashlib.sha256(Path(onnx_path).read_bytes()).hexdigest()
            expected = self.selector_cfg["selector_onnx_sha256"]
            if actual != expected:
                raise ValueError(f"Selector ONNX hash mismatch: expected {expected}, got {actual}")
        if getattr(selector, "resize_backend", None) != self.selector_cfg["resize_backend"]:
            raise ValueError("Selector resize backend differs from training cache")
        self.model = PositionMobileNetV3(
            pretrained=False,
            dropout=float(cfg["dropout"]),
            frame_chunk_size=int(cfg["frame_chunk_size"]),
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()

    def _letterbox(self, gray):
        target_h, target_w = self.image_size
        h, w = gray.shape
        scale = min(target_w / w, target_h / h)
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        resized = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        x = (target_w - new_w) // 2
        y = (target_h - new_h) // 2
        canvas[y:y + new_h, x:x + new_w] = resized
        return canvas

    def predict_patient(self, sweeps):
        if not isinstance(sweeps, (list, tuple)) or not sweeps:
            raise ValueError("sweeps must be a nonempty list of [T,H,W] uint8 arrays")
        selected_sweeps = sweeps[:self.max_sweeps]
        S = len(selected_sweeps)
        F = self.frames_per_sweep
        H, W = self.image_size
        images = torch.zeros((1, S, F, 1, H, W), dtype=torch.float32)
        frame_mask = torch.zeros((1, S, F), dtype=torch.bool)
        sweep_mask = torch.ones((1, S), dtype=torch.bool)
        metadata = []
        for s, frames in enumerate(selected_sweeps):
            if not isinstance(frames, np.ndarray) or frames.dtype != np.uint8 or frames.ndim != 3:
                raise TypeError(f"sweep {s}: expected uint8 ndarray [T,H,W]")
            if min(frames.shape) < 1:
                raise ValueError(f"sweep {s}: empty dimension")
            result = self.selector.predict_frames(
                frames,
                top_k=int(self.selector_cfg["top_k"]),
                smooth_window=int(self.selector_cfg["smooth_window"]),
                min_gap=int(self.selector_cfg["min_gap"]),
            )
            indices = [int(i) for i in result["candidate_indices"]][:F]
            if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(frames) for i in indices):
                raise ValueError(f"sweep {s}: invalid selector candidate indices")
            for f, idx in enumerate(indices):
                image = self._letterbox(frames[idx])
                images[0, s, f, 0] = torch.from_numpy(image.copy()).float() / 255.0
                frame_mask[0, s, f] = True
            metadata.append({"sweep_input_index": s, "selected_frame_indices": indices})
        with torch.inference_mode():
            logits = self.model(
                images.to(self.device),
                frame_mask.to(self.device),
                sweep_mask.to(self.device),
            )
            posterior = float(torch.sigmoid(logits)[0].cpu())
        return {
            "predicted_class": "posterior" if posterior >= 0.5 else "anterior",
            "posterior_probability": posterior,
            "anterior_probability": 1.0 - posterior,
            "n_sweeps_used": S,
            "n_frames_used": int(frame_mask.sum()),
            "selection": metadata,
        }
