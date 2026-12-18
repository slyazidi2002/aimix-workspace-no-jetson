"""Input handling for numpy sweeps: grayscale conversion, black-frame flags, AIMIX format adaptation, input checks.

The adaptation of non-AIMIX frame sizes is v0.2's, except the fan detection (v0.2.3, see fan_box): cut out the ultrasound
fan, scale it (aspect kept) to the typical training fan size and place it top-aligned, horizontally centred on a black
896 x 768 canvas. It is NOT the exact AIMIX builder rule (not available); results on adapted input are flagged.
"""

from __future__ import annotations

import cv2
import numpy as np

AIMIX_SIZE = (896, 768)        # width x height of the AIMIX training videos
TARGET_FAN = (866, 636)        # typical fan size in the training videos (Rabai median), as v0.2
BLACK_FRAME_MEAN = 10.0        # mean 0-255 intensity below this -> black frame (as v0.2)
MIN_SWEEP_SECONDS = 8.0        # SOP: about 10 s per sweep; shorter -> warning
MAX_BLACK_SHARE = 0.3          # more black frames than this -> warning


def to_gray(sweep: np.ndarray) -> tuple[np.ndarray, str | None]:
    """[T, H, W] uint8 (expected) or [T, H, W, 3] uint8 RGB -> [T, H, W] uint8. Any other dtype is rejected, never cast:
    casting e.g. 12 / 16-bit DICOM data to uint8 would wrap the intensities and still return a prediction."""
    a = np.asarray(sweep)
    if a.dtype != np.uint8:
        raise ValueError(f"expected uint8 (0-255) frames, got {a.dtype}; convert to 8-bit grayscale before calling")
    if a.ndim == 3:
        return a, None
    if a.ndim == 4 and a.shape[-1] == 3:
        return np.stack([cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2GRAY) for f in a]), \
            "3-channel input converted to grayscale (assumed RGB order)"
    raise ValueError(f"expected [frames, height, width] uint8, got shape {a.shape}")


def black_flags(frames: np.ndarray) -> np.ndarray:
    return frames.reshape(len(frames), -1).mean(1) < BLACK_FRAME_MEAN


FAN_PART_SHARE = 0.1           # connected pieces at least this share of the largest belong to the fan


def fan_box(frames: np.ndarray) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, x1, y0, y1) of the ultrasound fan: pixels not dark on average AND changing over the sweep,
    keeping only the large connected pieces. On-screen text (clock, patient ID, depth scale) also "changes" in a
    compressed video (flicker at the text edges), but it forms small separate pieces; a box around ALL changing pixels
    (v0.2.1 / v0.2.2) stretched over the whole Lumify screen."""
    g = frames[::10].astype(np.float32)
    mask = ((g.mean(0) > 8) & (g.std(0) > 3)).astype(np.uint8)
    if mask.sum() < 1000:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))   # join the fan across dark speckle
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    area = st[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(area >= FAN_PART_SHARE * area.max())
    if area[keep - 1].sum() < 1000:
        return None
    x, y, w, h = (st[keep, i] for i in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    return int(x.min()), int((x + w).max()), int(y.min()), int((y + h).max())


def adapt(frames: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, x1, y0, y1 = box
    c = frames[:, y0:y1, x0:x1]
    s = min(TARGET_FAN[0] / c.shape[2], TARGET_FAN[1] / c.shape[1])
    nw, nh = max(1, round(c.shape[2] * s)), max(1, round(c.shape[1] * s))
    w, h = AIMIX_SIZE
    out = np.zeros((len(frames), h, w), np.uint8)
    ox = (w - nw) // 2
    for i, f in enumerate(c):
        out[i, :nh, ox:ox + nw] = cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def sweep_checks(name: str, frames: np.ndarray, black: np.ndarray, fps: float | None,
                 n_frames: int | None = None) -> list[str]:
    """Warnings only (the prediction is still returned): short sweep, many black frames. Frame size / orientation is
    set by the recording device and is not a warning (it is reported in input_check.frame_size).
    n_frames: the sweep's total frame count when `frames` / `black` are a sample of it (AIMIX: the length uses the
    total, the black share is estimated on the sampled frames)."""
    t = len(frames)
    out = []
    if fps:
        secs = (n_frames if n_frames is not None else t) / fps
        if secs < MIN_SWEEP_SECONDS:
            out.append(f"{name}: {secs:.1f} s long (protocol: about 10 s)")
    if t and black.mean() > MAX_BLACK_SHARE:
        out.append(f"{name}: {black.mean():.0%} black frames (probe lifted or no contact?)")
    return out
