"""DICOM sweep decoding shared by main.py and its decode worker processes.

It imports only numpy / pydicom (cv2 only for RGB files), never main.py, so a worker process starts in about a
second and never loads the AI models. main.py splits a sweep's frames into chunks and decodes them in parallel
processes (SWEEP_DECODE_WORKERS): JPEG 2000 decoding is CPU work, and in separate processes it also stops
competing with the web server for Python's GIL (which made the next upload's transfer wait for the decode).
"""
import numpy as np
import pydicom


class SweepFormatError(ValueError):
    """A sweep file the models cannot read (shown to the nurse as an unreadable file, never a crash)."""
    pass


def dicom_to_8bit(frame: np.ndarray, ds) -> np.ndarray:
    """One decoded DICOM frame -> gray uint8 [H, W].
    Photometric interpretation (pixels decoded with as_rgb=False, so YBR stays YBR):
      MONOCHROME2 -> as is;  MONOCHROME1 -> inverted (0 = white);
      YBR_FULL / YBR_FULL_422 -> the Y (luminance) channel; YBR_PARTIAL_* -> Y stretched from 16-235 to 0-255;
      RGB -> luminance (BT.601, the same formula as OpenCV's BGR->gray used for MP4s).
    More than 8 bits stored -> scaled with the fixed range of the bit depth (never per-sweep min/max, which
    would change the contrast from sweep to sweep)."""
    pi = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
    if frame.ndim == 3:
        if pi.startswith("YBR"):
            frame = frame[..., 0]
        elif pi == "RGB":
            if frame.dtype == np.uint8:
                import cv2
                frame = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY)
            else:
                frame = frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114
        else:
            raise SweepFormatError(f"unsupported colour DICOM ({pi})")
    elif pi not in ("MONOCHROME1", "MONOCHROME2"):
        raise SweepFormatError(f"unsupported DICOM photometric interpretation {pi}")
    bits = int(getattr(ds, "BitsStored", 8) or 8)
    if frame.dtype != np.uint8 or bits != 8:
        f = frame.astype(np.float32)
        if bits > 8:
            f = f * (255.0 / (2 ** bits - 1))
        frame = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    if pi == "MONOCHROME1":
        frame = 255 - frame
    elif "PARTIAL" in pi:
        # YBR_PARTIAL_*: video-style brightness range (black 16, white 235) -> stretch to 0-255, as OpenCV
        # does for MP4s. (JPEG's YBR_FULL is already 0-255.)
        frame = np.clip(np.rint((frame.astype(np.float32) - 16.0) * (255.0 / 219.0)), 0, 255).astype(np.uint8)
    return frame


def decode_frames(path: str, start: int, stop: int):
    """Frames [start, stop) of a multi-frame DICOM -> (start, gray uint8 [n, H, W]). Runs in a worker process.
    Any decoding problem comes back as a SweepFormatError (always picklable), never another exception type."""
    from pydicom.pixels import iter_pixels
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        out = np.empty((stop - start, int(ds.Rows), int(ds.Columns)), np.uint8)
        t = 0
        for frame in iter_pixels(path, as_rgb=False, indices=list(range(start, stop))):
            out[t] = dicom_to_8bit(frame, ds)
            t += 1
        return start, out[:t]
    except SweepFormatError:
        raise
    except Exception as e:
        raise SweepFormatError(f"the DICOM pixels could not be decoded ({type(e).__name__}: {e})")
