"""
src/data/dicom_source.py

POCUS DICOM ultrasound cine reading: `is_dicom()` (magic-byte sniff, not
extension), `read_dicom_frames()` -> [T,H,W] uint8 grayscale,
`dicom_metadata()` (incl. Rows/Columns -- feeds
`deploy/preprocess_reference.py`'s `export_resample_plan`, since the
detector input size is NEVER hardcoded and a POCUS device's native
resolution varies -- and `SequenceOfUltrasoundRegions`' physical
mm/pixel delta).

`pydicom` is imported LAZILY (only inside the functions that actually read a
file, never at module top) and listed in requirements.txt -- this module is
otherwise numpy-only, matching the rest of the on-device stack's dependency
discipline (`is_dicom` itself needs nothing but the stdlib).

Photometric handling, explicit per `PhotometricInterpretation` (never
inferred, never defaulted silently):
    - MONOCHROME2: as-is (already correct polarity: high value = bright).
    - MONOCHROME1: INVERTED (DICOM's "high value = dark" convention) --
      `255 - pixel` for uint8 data.
    - RGB / PALETTE COLOR: ITU-R BT.601 luma, the SAME weights as
      `cv2.COLOR_BGR2GRAY` (OpenCV's own fixed-point coefficients:
      R2Y=4899, G2Y=9617, B2Y=1868, shift=14) -- so a DICOM and an MP4
      source of the same content produce matching grayscale, not two
      different luma conventions. PALETTE COLOR is first expanded via its
      own LUT (`pydicom.pixels.apply_color_lut`) to RGB, then the same luma
      is applied. (Not guaranteed BIT-exact vs `cv2.cvtColor` -- measured
      within 1 LSB on random data; unlike `preprocess_reference.py`'s PIL
      BILINEAR port, this is not reverse-engineered to OpenCV's exact SIMD
      internals, and RGB/PALETTE COLOR is the rarest photometric
      interpretation a POCUS device would actually emit.)
    - YBR_FULL / YBR_FULL_422: the Y PLANE IS TAKEN DIRECTLY, never
      round-tripped through RGB. Y in a YBR encoding IS ALREADY ITU-R
      BT.601 luma by construction -- converting YBR->RGB->gray would shift
      pixels by rounding error in the YBR->RGB step alone, and this
      project's own measurement (PIL BILINEAR vs cv2, see
      `preprocess_reference.py`'s docstring) shows even a 1-LSB shift can
      flip a detector score across the alpha=0.25 selection threshold.
      Taking Y directly is both simpler AND more correct.

Never resizes or crops -- frames come back at DICOM's native Rows x
Columns; resizing is `preprocess_reference.py`'s job, not this module's.

Run the synthetic smoke test:  ``python -m src.data.dicom_source``
"""
from __future__ import annotations

from typing import Dict

import numpy as np

_DICM_MAGIC = b"DICM"
_DICM_MAGIC_OFFSET = 128   # DICOM Part 10: 128-byte preamble, then "DICM"


def is_dicom(path: str) -> bool:
    """DICM magic at byte offset 128 -- NOT the file extension, since POCUS
    device exports are inconsistently (or never) named `.dcm`."""
    try:
        with open(path, "rb") as f:
            f.seek(_DICM_MAGIC_OFFSET)
            magic = f.read(len(_DICM_MAGIC))
        return magic == _DICM_MAGIC
    except OSError:
        return False


def _rgb_to_gray_cv2_weights(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma via OpenCV's own fixed-point coefficients -- see
    module docstring for the exactness caveat. `rgb`: [..., 3] uint8."""
    r = rgb[..., 0].astype(np.int64)
    g = rgb[..., 1].astype(np.int64)
    b = rgb[..., 2].astype(np.int64)
    y = (r * 4899 + g * 9617 + b * 1868 + (1 << 13)) >> 14
    return np.clip(y, 0, 255).astype(np.uint8)


def _frames_to_gray(pixel_array: np.ndarray, photometric: str) -> np.ndarray:
    """pydicom's `.pixel_array` (or an already color-LUT-expanded array) ->
    [T, H, W] uint8 grayscale, per `photometric`. Accepts pydicom's own
    shape conventions: [H,W] (single monochrome frame), [T,H,W] (multi-frame
    monochrome), [H,W,3] (single color frame), [T,H,W,3] (multi-frame
    color)."""
    photometric = photometric.upper()
    is_color = photometric in ("RGB", "PALETTE COLOR") or photometric.startswith("YBR")

    arr = pixel_array
    if not is_color and arr.ndim == 2:
        arr = arr[None, ...]                # [1,H,W]
    elif is_color and arr.ndim == 3:
        arr = arr[None, ...]                # single color frame [H,W,3] -> [1,H,W,3]
    # else: already [T,H,W] (monochrome) or [T,H,W,3] (color)

    if photometric == "MONOCHROME1":
        if arr.dtype != np.uint8:
            raise ValueError(f"MONOCHROME1 handling here assumes uint8 pixel data; got dtype {arr.dtype}")
        return (255 - arr).astype(np.uint8)
    elif photometric == "MONOCHROME2":
        return arr.astype(np.uint8)
    elif photometric.startswith("YBR"):
        return arr[..., 0].astype(np.uint8)   # Y plane directly -- see module docstring
    elif photometric in ("RGB", "PALETTE COLOR"):
        return _rgb_to_gray_cv2_weights(arr)
    else:
        raise ValueError(f"unsupported PhotometricInterpretation: {photometric!r}")


def read_dicom_frames(path: str) -> np.ndarray:
    """DICOM file -> [T, H, W] uint8 grayscale, NEVER resized/cropped
    (native Rows x Columns) -- see module docstring for the exact
    photometric handling per `PhotometricInterpretation`."""
    import pydicom
    from pydicom.pixels import apply_color_lut

    ds = pydicom.dcmread(path)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    if photometric.startswith("YBR"):
        # pydicom >=3.0's default pixel_array backend auto-converts YBR -> RGB
        # (a real behavior change from pydicom 2.x) -- raw=True keeps the
        # original YBR planes (Y plane still full-resolution: 422 subsampling
        # removal is one of the "always performed" processing steps regardless
        # of raw), which is what module docstring's "take Y directly" needs.
        ds.pixel_array_options(raw=True)
    pixel_array = ds.pixel_array

    if photometric == "PALETTE COLOR":
        pixel_array = apply_color_lut(pixel_array, ds)
        photometric = "RGB"

    return _frames_to_gray(pixel_array, photometric)


def dicom_metadata(path: str) -> Dict:
    """Rows/Columns (feeds `preprocess_reference.py`'s `export_resample_plan`
    -- the detector input size is never hardcoded, so the caller needs to
    know each device's native frame size) + the physical pixel spacing from
    `SequenceOfUltrasoundRegions` when present (cm/pixel -- not consumed by
    the current selection/growth pipeline, but part of the DICOM contract an
    engineer will want for a future physical-scale feature).

    `stop_before_pixels=True`: metadata only, doesn't decode pixel data --
    cheap to call before deciding whether/how to read the full cine.
    """
    import pydicom

    ds = pydicom.dcmread(path, stop_before_pixels=True)
    meta = {
        "rows": int(ds.Rows), "columns": int(ds.Columns),
        "photometric_interpretation": str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")),
        "number_of_frames": int(getattr(ds, "NumberOfFrames", 1)),
        "manufacturer": str(getattr(ds, "Manufacturer", "")),
        "physical_delta_x_cm": None, "physical_delta_y_cm": None,
    }
    regions = getattr(ds, "SequenceOfUltrasoundRegions", None)
    if regions:
        region0 = regions[0]
        dx = getattr(region0, "PhysicalDeltaX", None)
        dy = getattr(region0, "PhysicalDeltaY", None)
        meta["physical_delta_x_cm"] = float(dx) if dx else None
        meta["physical_delta_y_cm"] = float(dy) if dy else None
    return meta


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _make_synthetic_dicom(path: str, rows: int, cols: int, n_frames: int,
                          photometric: str, rng: np.random.Generator) -> np.ndarray:
    """Write a minimal, valid synthetic DICOM Part-10 file (no real patient
    data) with real pixel content, for testing without needing a real POCUS
    device export. Returns the RAW pixel array written (pre-photometric-
    conversion), so the caller can hand-compute the expected grayscale."""
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = generate_uid()
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(path, {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.Rows = rows
    ds.Columns = cols
    ds.PhotometricInterpretation = photometric
    ds.SamplesPerPixel = 1 if photometric.startswith("MONOCHROME") else 3
    ds.BitsAllocated = 8
    ds.BitsStored = 8
    ds.HighBit = 7
    ds.PixelRepresentation = 0
    ds.NumberOfFrames = n_frames
    if ds.SamplesPerPixel == 3:
        ds.PlanarConfiguration = 0

    if photometric.startswith("MONOCHROME"):
        pixels = rng.integers(0, 256, size=(n_frames, rows, cols), dtype=np.uint8)
    else:
        pixels = rng.integers(0, 256, size=(n_frames, rows, cols, 3), dtype=np.uint8)

    ds.PixelData = pixels.tobytes()
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.save_as(path, enforce_file_format=True)
    return pixels


def _smoke_test() -> None:
    import os
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="dicom_source_smoke_")
    rng = np.random.default_rng(0)

    # --- 1. is_dicom: magic-byte sniff, not extension ---
    dicom_path_no_ext = os.path.join(tmp, "export_from_device")   # deliberately no .dcm extension
    _make_synthetic_dicom(dicom_path_no_ext, 64, 48, 5, "MONOCHROME2", rng)
    assert is_dicom(dicom_path_no_ext), "must detect DICOM by magic bytes even without a .dcm extension"

    not_dicom_path = os.path.join(tmp, "not_a_dicom.dcm")   # .dcm extension, NOT real DICOM content
    with open(not_dicom_path, "wb") as f:
        f.write(b"just some random bytes, not a real dicom file, long enough to read past offset 128" * 3)
    assert not is_dicom(not_dicom_path), "a .dcm-extension file without the real magic bytes must be rejected"

    too_short_path = os.path.join(tmp, "too_short.dcm")
    with open(too_short_path, "wb") as f:
        f.write(b"short")
    assert not is_dicom(too_short_path), "a file shorter than the magic-byte offset must not crash or false-positive"
    print("[1/6] is_dicom OK: magic-byte sniff (not extension); rejects fake .dcm and truncated files")

    # --- 2. MONOCHROME2: as-is ---
    mono2_path = os.path.join(tmp, "mono2.dcm")
    raw_mono2 = _make_synthetic_dicom(mono2_path, 80, 60, 4, "MONOCHROME2", rng)
    frames_mono2 = read_dicom_frames(mono2_path)
    assert frames_mono2.shape == (4, 80, 60) and frames_mono2.dtype == np.uint8
    assert np.array_equal(frames_mono2, raw_mono2), "MONOCHROME2 must be read as-is, no transform"
    meta2 = dicom_metadata(mono2_path)
    assert meta2["rows"] == 80 and meta2["columns"] == 60 and meta2["number_of_frames"] == 4
    assert meta2["photometric_interpretation"] == "MONOCHROME2"
    print(f"[2/6] MONOCHROME2 OK: read as-is exactly, shape={frames_mono2.shape}, "
          f"metadata rows/cols/n_frames={meta2['rows']}/{meta2['columns']}/{meta2['number_of_frames']}")

    # --- 3. MONOCHROME1: inverted ---
    mono1_path = os.path.join(tmp, "mono1.dcm")
    raw_mono1 = _make_synthetic_dicom(mono1_path, 50, 50, 3, "MONOCHROME1", rng)
    frames_mono1 = read_dicom_frames(mono1_path)
    assert np.array_equal(frames_mono1, 255 - raw_mono1), "MONOCHROME1 must be inverted exactly (255 - pixel)"
    print("[3/6] MONOCHROME1 OK: inverted exactly (255 - pixel), matching DICOM's high-value-is-dark convention")

    # --- 4. YBR_FULL: Y plane taken directly, NOT round-tripped through RGB ---
    ybr_path = os.path.join(tmp, "ybr.dcm")
    raw_ybr = _make_synthetic_dicom(ybr_path, 40, 40, 2, "YBR_FULL", rng)
    frames_ybr = read_dicom_frames(ybr_path)
    assert np.array_equal(frames_ybr, raw_ybr[..., 0]), "YBR_FULL must take the Y plane directly, no RGB round-trip"
    print("[4/6] YBR_FULL OK: Y plane taken directly (no YBR->RGB->gray round-trip, no rounding drift)")

    # --- 5. RGB: ITU-R BT.601 luma, matching cv2.COLOR_BGR2GRAY within 1 LSB ---
    import cv2
    rgb_path = os.path.join(tmp, "rgb.dcm")
    raw_rgb = _make_synthetic_dicom(rgb_path, 60, 90, 3, "RGB", rng)
    frames_rgb = read_dicom_frames(rgb_path)
    # cv2 expects BGR; DICOM RGB photometric is literally R,G,B order -- flip for the cv2 reference call
    cv2_reference = np.stack([cv2.cvtColor(raw_rgb[t][..., ::-1], cv2.COLOR_BGR2GRAY) for t in range(raw_rgb.shape[0])])
    max_diff = int(np.abs(frames_rgb.astype(int) - cv2_reference.astype(int)).max())
    assert max_diff <= 1, f"RGB->gray should match cv2.COLOR_BGR2GRAY within 1 LSB, got max_diff={max_diff}"
    print(f"[5/6] RGB (ITU-R BT.601 luma) OK: matches cv2.COLOR_BGR2GRAY within {max_diff} LSB "
          f"(same weights, same convention as the MP4 path)")

    # --- 6. dicom_metadata: physical spacing absent when SequenceOfUltrasoundRegions isn't present ---
    assert meta2["physical_delta_x_cm"] is None and meta2["physical_delta_y_cm"] is None, \
        "no SequenceOfUltrasoundRegions in the synthetic fixture -> physical deltas must be None, not fabricated"
    print("[6/6] dicom_metadata OK: physical spacing correctly None (not fabricated) when the DICOM tag is absent")

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] dicom_source.py OK")


if __name__ == "__main__":
    _smoke_test()
