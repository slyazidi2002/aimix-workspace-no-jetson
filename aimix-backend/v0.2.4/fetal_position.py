"""fetal_position_v0.2.4 -- Python API: one exam as numpy arrays in, v0.2's result dict out. No PyTorch.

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
MODEL_VERSION = "fetal_position_v0.2.4"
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
    def __init__(self, model_dir: Path = HERE / "model", providers: list[str] | None = None, batch_size: int = 32,
                 frames_per_sweep: int | None | str = "config"):
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.encoder = OnnxEncoder(self.model_dir / "mobilefetalclip.onnx", providers, batch_size)
        self.scorer = FetalPositionV2(self.model_dir)
        # Frames encoded per sweep: N evenly spaced frames (first and last included), or None = every frame.
        # "config" (default) takes config.json's "frames_per_sweep" (absent = every frame). The classifier weights and
        # thresholds are v0.2's, fitted on every frame: with sampling they are NOT re-validated.
        self.frames_per_sweep = (self.scorer.cfg.get("frames_per_sweep") if frames_per_sweep == "config"
                                 else frames_per_sweep)
        self.load_seconds = time.perf_counter() - t0

    def sample_indices(self, n_total: int) -> np.ndarray:
        """Indices of the frames encoded from a sweep of n_total frames: frames_per_sweep evenly spaced frames, first
        and last included (every frame when sampling is off or the sweep is shorter). A caller that decodes only these
        frames passes them with n_total to predict_stream."""
        n = self.frames_per_sweep
        return (np.unique(np.linspace(0, n_total - 1, n).round().astype(int)) if n and n_total > n
                else np.arange(n_total))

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
        encoded, counts, sizes, warnings, boxes, t_enc, used = [], {}, set(), [], {}, 0.0, {}

        def unavailable(reason: str) -> dict:   # keeps the frame counts and warnings gathered so far
            return not_available(reason, per_sweep_frame_counts=counts, input_check={"warnings": warnings, "fan_box": boxes})

        for i, item in enumerate(sweeps):
            # (frames, fps): every frame of the sweep, sampled here.
            # (frames, fps, total_frames) [AIMIX]: the caller already sampled the sweep at
            # self.sample_indices(total_frames) (decoding only those frames); positions and the length use the total.
            raw, sweep_fps, total = (tuple(item) + (None,))[:3]
            name = f"sweep_{i + 1:02d}"
            if i >= max(N_SWEEPS):
                return unavailable(f"more than {max(N_SWEEPS)} sweeps")
            a = np.asarray(raw)
            del raw
            if total is None:
                T = len(a) if a.ndim in (3, 4) else 0
                idx = self.sample_indices(T)
                a = a[idx] if a.ndim in (3, 4) else a       # [AIMIX] sample first: the fan box, black flags and
                #                                              adaptation below only see the frames that are encoded
            else:
                T = int(total)
                idx = self.sample_indices(T)
                if a.ndim in (3, 4) and len(a) != len(idx):
                    return unavailable(f"{name}: {len(a)} frames given, expected the {len(idx)} sampled frames "
                                       f"of {T}")
            try:
                frames, note = to_gray(a)
            except ValueError as e:
                return unavailable(f"{name}: {e}")
            del a
            if note:
                warnings.append(f"{name}: {note}")
            if len(frames) == 0:
                return unavailable(f"{name}: no frames")
            h, w = frames.shape[1:]
            sizes.add(f"{w}x{h}")
            if (w, h) == AIMIX_SIZE:
                black = black_flags(frames)      # training format: whole frame, as in training and v0.2
            else:
                box = fan_box(frames)
                if box is None:
                    return unavailable(f"{name}: frame size {w}x{h} and no ultrasound fan could be located")
                # Black frames are judged inside the located ultrasound region only, so the size of a device's
                # black screen border does not matter (v0.2.1 used the whole screen: on the Lumify, with its wide
                # black border, every frame counted as black).
                x0, x1, y0, y1 = box
                boxes[name] = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}
                black = black_flags(frames[:, y0:y1, x0:x1])
                frames = adapt(frames, box)
            warnings += sweep_checks(name, frames, black, sweep_fps, n_frames=T)
            # [AIMIX] Frame sampling happens above, before the fan box, black flags and adaptation (upstream v0.2.4
            # ran those on every frame and sampled only the encoder input). Each kept frame keeps its ORIGINAL
            # position along the sweep (0..1), which the segments, bins and uterus grid need.
            pos = idx / max(T - 1, 1)
            counts[name] = int((~black).sum())
            used[name] = {"frames_total": int(T), "frames_encoded": int(len(idx))}
            t0 = time.perf_counter()
            encoded.append({"embeddings": self.encoder.encode(frames), "is_black": black, "pos": pos})
            t_enc += time.perf_counter() - t0
            del frames
        if len(encoded) not in N_SWEEPS:
            return unavailable(f"expected 10 (5x5 protocol) or 6 (3x3 protocol) sweeps, got {len(encoded)}")
        t0 = time.perf_counter()
        try:
            r = self.scorer.predict(encoded)
        except VisitError as e:
            return unavailable(str(e))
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
               "frames_per_sweep": self.frames_per_sweep,          # None = every frame (as v0.2.4)
               "per_sweep_frames_used": used,
               "input_check": {"frame_size": sorted(sizes), "adapted": adapted, "warnings": warnings}}
        if self.frames_per_sweep:
            out["sampling_note"] = (f"{self.frames_per_sweep} evenly spaced frames per sweep; the classifier and its "
                                    "thresholds were fitted on every frame and are not re-validated for sampling.")
        if boxes:   # where the ultrasound image was found on the screen (pixels), so a device team can check it
            out["input_check"]["fan_box"] = boxes
        if adapted:
            out["input_check"]["note"] = ADAPTED_NOTE
        if timing:
            # Python API: prediction only (the model is loaded once, decoding is the caller's); the CLI adds
            # video_decode and an end-to-end total, as in v0.2.
            out["timing_seconds"] = {"model_load": round(self.load_seconds, 2), "mobilefetalclip_inference": round(t_enc, 2),
                                     "feature_and_classify": round(t_cls, 2), "total": round(time.perf_counter() - t_start, 2)}
        return out
