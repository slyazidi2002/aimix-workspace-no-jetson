"""fetal_position_v0.2.1 -- Python API: one exam as numpy arrays in, v0.2's result dict out. No PyTorch.

    from fetal_position import FetalPosition
    fp = FetalPosition()                                   # loads the model once
    result = fp.predict(sweeps, fps=[20.0] * len(sweeps))  # sweeps: list of 10 or 6 arrays [T, H, W] uint8

`sweeps` in scanning order: V1..VK, then H1..HK (K = 5 or 3). Each array = every decoded frame of one sweep, grayscale
uint8 (DICOM: the luminance Y, converted to 8 bit), original resolution, frame order. `fps` (optional, per sweep or one
number) enables the sweep-length check. Sweeps are processed one at a time: only their embeddings are kept, so a
caller can also stream them (predict_stream) instead of holding the whole exam in memory. The model is v0.2's,
unchanged; only the input path is new.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from fetal_position_v2 import FetalPositionV2, VisitError
from pipeline.encoder import OnnxEncoder
from pipeline.input_format import AIMIX_SIZE, adapt, black_flags, fan_box, sweep_checks, to_gray

HERE = Path(__file__).resolve().parent
MODEL_VERSION = "fetal_position_v0.2.1"
N_SWEEPS = (10, 6)
LABELS = {"cephalic": "cephalic", "check presentation": "uncertain", "non-cephalic": "non_cephalic"}
ADAPTED_NOTE = ("input was not in the AIMIX training format (896 x 768); the ultrasound fan was cut out, scaled and placed "
                "like in training (as v0.2). This adaptation is NOT validated: interpret the result with caution.")


def not_available(reason: str, **extra) -> dict:
    return {"model_version": MODEL_VERSION,
            "prediction": {"cephalic_probability": None, "non_cephalic_probability": None,
                           "predicted_label": "not_available", "decision_threshold": None},
            "reason": reason, **extra}


class FetalPosition:
    def __init__(self, model_dir: Path = HERE / "model", providers: list[str] | None = None, batch_size: int = 32):
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.encoder = OnnxEncoder(self.model_dir / "mobilefetalclip.onnx", providers, batch_size)
        self.scorer = FetalPositionV2(self.model_dir)
        self.load_seconds = time.perf_counter() - t0

    def predict(self, sweeps: list[np.ndarray], fps: float | list[float] | None = None, timing: bool = True) -> dict:
        """All sweeps of one exam as a list (as decoded by the caller)."""
        if len(sweeps) not in N_SWEEPS:
            return not_available(f"expected 10 (5x5 protocol) or 6 (3x3 protocol) sweeps, got {len(sweeps)}")
        fps_list = list(fps) if isinstance(fps, (list, tuple)) else [fps] * len(sweeps)
        if len(fps_list) != len(sweeps):
            return not_available(f"got {len(fps_list)} fps values for {len(sweeps)} sweeps")
        return self.predict_stream(zip(sweeps, fps_list), timing)

    def predict_stream(self, sweeps: Iterable[tuple[np.ndarray, float | None]], timing: bool = True) -> dict:
        """Sweeps one at a time as (frames, fps) pairs, in scanning order (e.g. a generator that decodes each sweep only
        when asked). Each sweep is released after encoding; only embeddings and black flags are kept."""
        t_start = time.perf_counter()
        encoded, counts, sizes, warnings, t_enc = [], {}, set(), [], 0.0
        for i, (raw, sweep_fps) in enumerate(sweeps):
            name = f"sweep_{i + 1:02d}"
            if i >= max(N_SWEEPS):
                return not_available(f"more than {max(N_SWEEPS)} sweeps", per_sweep_frame_counts=counts)
            try:
                frames, note = to_gray(raw)
            except ValueError as e:
                return not_available(f"{name}: {e}", per_sweep_frame_counts=counts)
            del raw
            if note:
                warnings.append(f"{name}: {note}")
            if len(frames) == 0:
                return not_available(f"{name}: no frames", per_sweep_frame_counts=counts)
            h, w = frames.shape[1:]
            sizes.add(f"{w}x{h}")
            black = black_flags(frames)          # on the frames as delivered (as v0.2)
            warnings += sweep_checks(name, frames, black, sweep_fps)
            if (w, h) != AIMIX_SIZE:
                box = fan_box(frames)
                if box is None:
                    return not_available(f"{name}: frame size {w}x{h} and no ultrasound fan could be located",
                                         per_sweep_frame_counts=counts)
                frames = adapt(frames, box)
            counts[name] = int((~black).sum())
            t0 = time.perf_counter()
            encoded.append({"embeddings": self.encoder.encode(frames), "is_black": black})
            t_enc += time.perf_counter() - t0
            del frames
        if len(encoded) not in N_SWEEPS:
            return not_available(f"expected 10 (5x5 protocol) or 6 (3x3 protocol) sweeps, got {len(encoded)}",
                                 per_sweep_frame_counts=counts)
        t0 = time.perf_counter()
        try:
            r = self.scorer.predict(encoded)
        except VisitError as e:
            return not_available(str(e), per_sweep_frame_counts=counts)
        t_cls = time.perf_counter() - t0
        adapted = sizes != {f"{AIMIX_SIZE[0]}x{AIMIX_SIZE[1]}"}
        out = {"model_version": MODEL_VERSION,
               "prediction": {"cephalic_probability": round(1 - r["p_non_cephalic"], 4),
                              "non_cephalic_probability": round(r["p_non_cephalic"], 4),
                              "predicted_label": LABELS[r["level"]],
                              "decision_threshold": r["threshold"],
                              "non_cephalic_threshold": r["threshold_non_cephalic"],
                              "level": r["level"]},
               "protocol": {"5x5": "10 sweeps (5x5)", "3x3": "6 sweeps (3x3)"}[r["path"]],
               "per_sweep_frame_counts": counts,
               "input_check": {"frame_size": sorted(sizes), "adapted": adapted, "warnings": warnings}}
        if adapted:
            out["input_check"]["note"] = ADAPTED_NOTE
        if timing:
            # Python API: prediction only (the model is loaded once, decoding is the caller's); the CLI adds
            # video_decode and an end-to-end total, as in v0.2.
            out["timing_seconds"] = {"model_load": round(self.load_seconds, 2), "mobilefetalclip_inference": round(t_enc, 2),
                                     "feature_and_classify": round(t_cls, 2), "total": round(time.perf_counter() - t_start, 2)}
        return out
