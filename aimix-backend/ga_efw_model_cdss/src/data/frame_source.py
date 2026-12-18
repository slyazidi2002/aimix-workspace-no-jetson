"""
Load frames for a sweep. Dispatches by content (never by extension): DICOM
(magic-byte sniff) -> `data/dicom_source.py`; else NPZ (`np.load`); else MP4
via `cv2`. Preserves pixel spacing, consistent with the rest of the pipeline.

NPZ files are expected to store frames under a key named "frames" (falls back
to the first key present if not, so it tolerates a differently-named single-
array NPZ without hard-failing).

Run the synthetic smoke test:  ``python -m src.data.frame_source``
"""
from __future__ import annotations

import numpy as np


def load_sweep_frames(video_path: str) -> np.ndarray:
    """DICOM (detected by magic bytes, not extension -- a POCUS device export
    is often not named `.dcm`) -> `dicom_source.read_dicom_frames`; else NPZ
    (`np.load`); else MP4 via `cv2`. Returns [T, H, W] grayscale, native
    resolution (never resized/cropped here)."""
    from src.data.dicom_source import is_dicom, read_dicom_frames   # lazy: pydicom is only needed on this path
    if is_dicom(video_path):
        return read_dicom_frames(video_path)

    if video_path.endswith(".npz"):
        with np.load(video_path) as data:
            key = "frames" if "frames" in data else list(data.keys())[0]
            return data[key]

    import cv2
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        frames.append(gray)
    cap.release()
    if not frames:
        raise ValueError(f"no frames read from: {video_path}")
    return np.stack(frames)


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import os
    import shutil
    import tempfile

    tmp_dir = tempfile.mkdtemp(prefix="frame_source_smoke_")
    rng = np.random.default_rng(0)

    # --- 1. NPZ, standard "frames" key ---
    frames = rng.integers(0, 255, size=(12, 64, 48), dtype=np.uint8)
    npz_path = os.path.join(tmp_dir, "sweep_a.npz")
    np.savez(npz_path, frames=frames)
    loaded = load_sweep_frames(npz_path)
    assert loaded.shape == (12, 64, 48) and np.array_equal(loaded, frames)
    print(f"[1/4] NPZ ('frames' key) round-trip OK: shape={loaded.shape}, content matches exactly")

    # --- 2. NPZ, non-standard key name (fallback to first key) ---
    npz_path2 = os.path.join(tmp_dir, "sweep_b.npz")
    np.savez(npz_path2, some_other_key=frames)
    loaded2 = load_sweep_frames(npz_path2)
    assert np.array_equal(loaded2, frames)
    print("[2/4] NPZ (non-standard key) OK: falls back to the first array present")

    # --- 3. MP4 fallback via cv2 ---
    import cv2
    mp4_path = os.path.join(tmp_dir, "sweep_c.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(mp4_path, fourcc, 10, (48, 64), isColor=False)
    mp4_frames = rng.integers(0, 255, size=(8, 64, 48), dtype=np.uint8)
    for f in mp4_frames:
        writer.write(f)
    writer.release()

    loaded3 = load_sweep_frames(mp4_path)
    assert loaded3.shape[0] == 8 and loaded3.shape[1:] == (64, 48)
    print(f"[3/4] MP4 fallback OK: real video round-trip, shape={loaded3.shape}")

    # --- 4. DICOM dispatch: detected by magic bytes even with a non-.dcm name,
    #        routed to dicom_source.py, never falls through to the NPZ/MP4 paths ---
    from src.data.dicom_source import _make_synthetic_dicom
    dicom_path = os.path.join(tmp_dir, "device_export_no_extension")
    raw_dicom = _make_synthetic_dicom(dicom_path, 70, 90, 6, "MONOCHROME2", rng)
    loaded4 = load_sweep_frames(dicom_path)
    assert loaded4.shape == (6, 70, 90) and np.array_equal(loaded4, raw_dicom)
    print(f"[4/4] DICOM dispatch OK: detected by magic bytes (no .dcm extension), routed to "
          f"dicom_source.py, shape={loaded4.shape} matches exactly")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n[smoke] frame_source.py OK")


if __name__ == "__main__":
    _smoke_test()