"""Mock-data checks for the 24-frame input path (no patient data: every sweep is synthetic).

What it checks:
  1. android_compat.mp4_sample_count reads the frame count from the MP4 sample table (= frames FFmpeg decodes).
  2. drop_android_extra_frame drops only an extra last frame (decoded = table + 1), nothing else.
  3. load_sweep_sampled returns exactly load_sweep_frames(...)[indices] for MP4 and DICOM, with the decode cache
     on (memory-mapped .npy) and off (sampled decode).
  4. GA/EFW: preprocess_sweep on the 24 sampled frames == preprocess_sweep on the whole sweep (bit-identical).
  5. Fetal position v0.2.4: passing the 24 pre-sampled frames + total count gives the same result as passing every
     frame (the package samples first), and only 24 frames per sweep are encoded.

Run from aimix-backend/ with the backend's Python environment:
    MOCK_RAG=1 python android_tests/test_sampled_input.py
"""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

BACKEND = Path(__file__).resolve().parents[1]
os.chdir(BACKEND)
sys.path.insert(0, str(BACKEND))
os.environ.setdefault("MOCK_RAG", "1")
os.environ.setdefault("RESEARCH_REPO_PATH", str(BACKEND / "ga_efw_model_cdss"))      # as the Android launcher
os.environ.setdefault("EXPORT_DIR", str(BACKEND / "ga_efw_model_cdss" / "results" / "deploy" / "export"))

import cv2  # noqa: E402

FAILURES = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        FAILURES.append(name)


def mock_sweep(n_frames, w=1024, h=768, seed=0):
    """A synthetic screen recording: black screen, a speckled fan-shaped region that changes every frame, a static
    'clock' text in a corner. Not an ultrasound image: only shaped like one for the fan detection."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    cx, top = w // 2, h // 5
    r = np.hypot(xx - cx, yy - top)
    ang = np.degrees(np.arctan2(xx - cx, yy - top))
    fan = (r > 40) & (r < h * 0.7) & (np.abs(ang) < 35) & (yy > top)
    frames = np.zeros((n_frames, h, w), np.uint8)
    for t in range(n_frames):
        f = np.zeros((h, w), np.float32)
        f[fan] = 60 + 40 * np.sin(r[fan] / 15 + t / 5) + rng.normal(0, 25, fan.sum())
        img = np.clip(f, 0, 255).astype(np.uint8)
        cv2.putText(img, "12:00", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, 200, 2)
        frames[t] = img
    return frames


def write_mp4(frames, path, fps=20):
    h, w = frames.shape[1:]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h), isColor=True)
    assert vw.isOpened(), "no MP4 writer in this OpenCV"
    for f in frames:
        vw.write(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
    vw.release()


def write_dicom(frames, path):
    import pydicom
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.3.1"      # US multi-frame
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
    ds.Modality, ds.PatientName, ds.PatientID = "US", "MOCK^SWEEP", "MOCK"
    ds.NumberOfFrames, ds.Rows, ds.Columns = len(frames), frames.shape[1], frames.shape[2]
    ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    ds.PixelData = frames.tobytes()
    ds.save_as(str(path), enforce_file_format=True)


def main():
    import android_compat
    tmp = Path(tempfile.mkdtemp(prefix="mock_", dir=BACKEND / "android_tests"))
    try:
        # ---------------- 1-2: MP4 sample table, extra-frame guard ----------------
        frames = mock_sweep(57, seed=1)
        mp4 = tmp / "sweep_01.mp4"
        write_mp4(frames, mp4)
        cap, n_dec = cv2.VideoCapture(str(mp4)), 0
        while cap.grab():
            n_dec += 1
        cap.release()
        n_tab = android_compat.mp4_sample_count(mp4)
        check("mp4_sample_count = frames written = frames decoded", n_tab == 57 == n_dec, f"table {n_tab}, decoded {n_dec}")
        check("mp4_sample_count on a non-MP4 file is None", android_compat.mp4_sample_count(BACKEND / "main.py") is None)

        os.environ["AIMIX_DROP_EXTRA_FRAME"] = "1"            # simulate Android on this machine
        drop = android_compat.drop_android_extra_frame
        check("extra frame: table+1 -> table", drop(58, mp4) == 57)
        check("extra frame: table -> unchanged", drop(57, mp4) == 57)
        check("extra frame: table+2 -> unchanged (not the known pattern)", drop(59, mp4) == 59)
        check("extra frame: fewer than table -> unchanged", drop(50, mp4) == 50)
        del os.environ["AIMIX_DROP_EXTRA_FRAME"]

        # ---------------- 3: sampled loading == slicing the full decode ----------------
        import main as m
        from src.deploy.ondevice_runner_sv3 import preprocess_sweep, uniform_indices
        sys.path.insert(0, str(BACKEND / "v0.2.4"))
        from fetal_position import FetalPosition
        fp = FetalPosition(BACKEND / "v0.2.4" / "model", providers=["CPUExecutionProvider"], batch_size=32)
        check("v0.2.4 config: 24 frames per sweep", fp.frames_per_sweep == 24)
        ga_idx = lambda n: uniform_indices(n, 24)

        dcm = tmp / "sweep_02.dcm"
        write_dicom(mock_sweep(41, w=640, h=480, seed=2), dcm)
        for path in (mp4, dcm):
            full = m.decode_sweep(str(path))
            for label, fn in (("GA/EFW", ga_idx), ("position", fp.sample_indices)):
                for cache in (False, True):
                    m.SWEEP_CACHE = cache
                    if cache:
                        m.cache_sweep(str(path), return_frames=False)   # as the upload prefetch does
                    got, n = m.load_sweep_sampled(str(path), fn)
                    want = full[fn(len(full))]
                    check(f"{path.suffix} {label} sampled == full[idx] (cache {'on' if cache else 'off'})",
                          n == len(full) and got.shape == want.shape and np.array_equal(got, want),
                          f"{len(got)} of {n} frames")
            m.remove_sweep_cache(str(path))
        m.SWEEP_CACHE = True

        # ---------------- 4: GA/EFW preprocessing identical ----------------
        full = m.decode_sweep(str(mp4))
        sampled, _ = m.load_sweep_sampled(str(mp4), ga_idx)
        a, ma = preprocess_sweep(full, native_mm_per_px=0.3)
        b, mb = preprocess_sweep(sampled, native_mm_per_px=0.3)
        check("GA/EFW preprocess_sweep(24 sampled) == preprocess_sweep(whole sweep)",
              np.array_equal(a, b) and np.array_equal(ma, mb))

        # ---------------- 5: fetal position, pre-sampled vs whole sweeps ----------------
        sweeps = [mock_sweep(int(n), seed=10 + i) for i, n in enumerate([60, 61, 59, 62, 60, 58, 60, 63, 61, 60])]
        r_full = fp.predict_stream(((s, 20.0) for s in sweeps), timing=False)
        r_samp = fp.predict_stream(((s[fp.sample_indices(len(s))], 20.0, len(s)) for s in sweeps), timing=False)
        same = {k: v for k, v in r_full.items()} == {k: v for k, v in r_samp.items()}
        check("position: pre-sampled input gives the same result as whole sweeps", same,
              f"label {r_full['prediction']['predicted_label']}, p_non_cephalic "
              f"{r_full['prediction']['non_cephalic_probability']}")
        used = r_samp.get("per_sweep_frames_used", {})
        check("position: 24 frames encoded per sweep, totals kept",
              all(u["frames_encoded"] == 24 for u in used.values())
              and [u["frames_total"] for u in used.values()] == [len(s) for s in sweeps])
        r_bad = fp.predict_stream(((s[:10], 20.0, len(s)) for s in sweeps), timing=False)
        check("position: wrong number of pre-sampled frames -> not_available",
              r_bad["prediction"]["predicted_label"] == "not_available")
        warn = fp.predict_stream(((s[fp.sample_indices(len(s))], 20.0, len(s)) for s in sweeps), timing=False)
        short = [w for w in warn["input_check"]["warnings"] if "s long" in w]
        check("position: sweep length warning uses the total frame count (60 frames @ 20 fps = 3.0 s)",
              any("3.0 s long" in w for w in short), short[0] if short else "no warning")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{'ALL PASS' if not FAILURES else f'{len(FAILURES)} FAILED: ' + ', '.join(FAILURES)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
