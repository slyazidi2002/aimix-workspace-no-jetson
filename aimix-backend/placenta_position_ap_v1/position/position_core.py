"""Patient-level placenta anterior/posterior classification. Torch-free (ONNX Runtime + NumPy + OpenCV).

Each sweep: grayscale uint8 ndarray [T, H, W] (OpenCV decode, BGR -> gray), in acquisition order.
The selector must expose predict_frames(frames, smooth_window=..., top_k=..., min_gap=...).
This model does NOT assess low-lying placenta or previa.

Same maths as the original torch position_core.py + position_model.py:
  per sweep: selector -> first 4 candidate frames -> letterbox 224x224 -> /255
             -> ONNX encoder (gray->3ch, ImageNet norm, MobileNetV3-Small features, avg pool) -> 576 numbers
             -> mean over the sweep's frames
  patient:   mean over sweeps -> LayerNorm -> Linear -> sigmoid = posterior probability
The encoder, head weights and settings come from tools/export_position_onnx.py
(posterior probability within 4e-7 of the torch model).
"""
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = Path(__file__).resolve().parent

ENCODER_FILE = "position_ap_encoder_v1.onnx"
HEAD_FILE = "position_ap_head_v1.npz"
CONFIG_FILE = "position_ap_config_v1.json"
TRAINING_EQUIVALENT_RESIZE = ("pil", "torch")      # "torch" is the selector's alias of "pil"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class PlacentaPositionClassifier:
    def __init__(self, selector, model_dir=MODEL_DIR, providers=("CPUExecutionProvider",), verify_hashes=True):
        if selector is None or not hasattr(selector, "predict_frames"):
            raise TypeError("selector must provide predict_frames(frames, ...)")
        model_dir = Path(model_dir)
        conf = json.loads((model_dir / CONFIG_FILE).read_text())
        cfg = conf["model_config"]
        self.selector = selector
        self.selector_cfg = conf["selector_config"]
        self.class_mapping = conf["class_mapping"]
        self.threshold = float(conf.get("decision_threshold", 0.5))
        self.frames_per_sweep = int(cfg["frames_per_sweep"])
        self.max_sweeps = int(cfg["max_sweeps"])
        self.image_size = tuple(int(v) for v in cfg["image_size"])
        if self.frames_per_sweep < 1 or self.max_sweeps < 1:
            raise ValueError("Invalid model configuration")

        encoder_path = model_dir / ENCODER_FILE
        if verify_hashes:
            # The selector must be the exact ONNX the classifier was trained with
            onnx_path = getattr(selector, "onnx_path", None)
            if onnx_path is None:
                raise ValueError("Selector has no onnx_path; pass verify_hashes=False only after checking model identity")
            actual = _sha256(onnx_path)
            if actual != self.selector_cfg["selector_onnx_sha256"]:
                raise ValueError(f"Selector ONNX hash mismatch: expected {self.selector_cfg['selector_onnx_sha256']}, got {actual}")
            expected_encoder = conf.get("encoder_onnx_sha256")
            if expected_encoder and _sha256(encoder_path) != expected_encoder:
                raise ValueError("Encoder ONNX hash mismatch: re-export it with tools/export_position_onnx.py")
        if getattr(selector, "resize_backend", None) not in TRAINING_EQUIVALENT_RESIZE:
            raise ValueError("Selector resize backend must be 'pil' (same pixels as the training torch resize)")

        head = np.load(model_dir / HEAD_FILE)
        self.ln_weight = head["ln_weight"].astype(np.float64)
        self.ln_bias = head["ln_bias"].astype(np.float64)
        self.ln_eps = float(head["ln_eps"])
        self.fc_weight = head["fc_weight"].astype(np.float64)
        self.fc_bias = float(head["fc_bias"])

        self.encoder = ort.InferenceSession(str(encoder_path), providers=list(providers))
        self.encoder_input = self.encoder.get_inputs()[0].name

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

    def _head(self, patient_features):
        """LayerNorm (population variance, like torch) + Linear -> logit."""
        x = patient_features.astype(np.float64)
        z = (x - x.mean()) / np.sqrt(x.var() + self.ln_eps) * self.ln_weight + self.ln_bias
        return float(z @ self.fc_weight + self.fc_bias)

    def predict_patient(self, sweeps):
        """sweeps: list/tuple OR an iterable (e.g. a generator that decodes one sweep at a time).
        Only the first max_sweeps (10) are used; each sweep is released after its features are computed."""
        if sweeps is None:
            raise ValueError("sweeps must be a nonempty sequence of [T,H,W] uint8 arrays")
        sweep_features, metadata = [], []
        best = None          # the chosen frame with the highest selector score, kept for display only
        for s, frames in enumerate(itertools.islice(iter(sweeps), self.max_sweeps)):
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
            indices = [int(i) for i in result["candidate_indices"]][:self.frames_per_sweep]
            if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= len(frames) for i in indices):
                raise ValueError(f"sweep {s}: invalid selector candidate indices")
            images = np.stack([self._letterbox(frames[i]) for i in indices]).astype(np.float32)[:, None] / np.float32(255.0)
            features = self.encoder.run(None, {self.encoder_input: images})[0]      # [n_frames, 576]
            sweep_features.append(features.mean(axis=0))                             # mean over this sweep's frames
            scores = [float(result["smoothed_scores"][i]) for i in indices]
            metadata.append({"sweep_input_index": s, "selected_frame_indices": indices,
                             "selected_frame_scores": scores})
            top = int(np.argmax(scores))
            if best is None or scores[top] > best["smoothed_score"]:
                best = {"sweep_input_index": s, "frame_index": indices[top], "smoothed_score": scores[top],
                        "image": frames[indices[top]].copy()}                    # one gray uint8 frame

            del frames, images

        if not sweep_features:
            raise ValueError("sweeps must be a nonempty sequence of [T,H,W] uint8 arrays")
        logit = self._head(np.mean(np.stack(sweep_features), axis=0))                # mean over sweeps
        posterior = float(1.0 / (1.0 + np.exp(-logit)))
        return {
            "predicted_class": self.class_mapping["1"] if posterior >= self.threshold else self.class_mapping["0"],
            "posterior_probability": posterior,
            "anterior_probability": 1.0 - posterior,
            "n_sweeps_used": len(sweep_features),
            "n_frames_used": sum(len(m["selected_frame_indices"]) for m in metadata),
            "selection": metadata,
            # Frame shown to the nurse: among the frames the model used, the one the selector scored highest
            # (most likely to show the placenta). "image" is the raw gray frame; callers save it and drop it.
            "best_frame": best,
        }
