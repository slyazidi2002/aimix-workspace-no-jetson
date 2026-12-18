#!/usr/bin/env python3
"""How much do the three AIMIX models change when the sweeps have a lower resolution?

For every exam folder, each sweep is decoded once (exactly as main.py does: MP4 via OpenCV BGR->gray, DICOM via
its luminance), then every model is run at each scale:

    1     the incoming resolution (reference)
    0.5   width and height halved   (1/4 of the pixels)
    0.25  width and height / 4      (1/16 of the pixels)

Two ways to lower the resolution (--mode):
  native     the smaller frames are given to the models as they are. This is what a real lower-resolution
             pipeline would do (less memory, less resize work). GA/EFW gets mm_per_px / scale, so the physical
             size stays right. NOTE: fetal position treats any size other than 896x768 as a "foreign" format and
             runs its (unvalidated) adaptation step, so its result also reflects that step.
  roundtrip  downscale, then scale back up to the original size. Same geometry and format as the original, so
             it measures ONLY the detail that is lost (fetal position is not pushed into its adaptation step).
  both       (default) run both.

Output: one CSV row per exam x scale x mode (all model outputs, times, decoded size), and a summary of how far
each setting moves the results from the full-resolution reference:
    GA (days), EFW (%), SGA probability, fetal-position level and probability, placenta class and probability.
Agreement with the reference is a quick filter, not accuracy: real accuracy needs labelled exams.

Run on the Jetson, inside the backend container, when NO nurse is using the device (it loads all three models):

    python3 resolution_test.py temp_sessions/P123_2026-10-19 temp_sessions/P124_2026-10-20 --out res.csv
    python3 resolution_test.py temp_sessions/*/ --scales 1 0.5 0.25 --mode both --models ga fetal placenta

Paths and settings come from the same environment variables as main.py (EXPORT_DIR, RESEARCH_REPO_PATH,
POSITION_PKG_DIR, POSITION_MODEL_DIR, PLACENTA_AP_DIR, DEPLOYMENT_CENTER).

Sweep order (fetal position gives each slot its own weights, so the order matters):
  - folders saved by the server (sweep_01.dcm / sweep_01.mp4 ...) are used in slot order, as main.py does;
  - any other names (e.g. raw exports "2_25_3053..._01.dcm", "video_000002_1790754871806.mp4") are put in
    recording order with the SAME rules as the app's batch upload:
        DICOM: AcquisitionDateTime > AcquisitionDate+Time > ContentDate+Time, then InstanceNumber,
               then the file's modified date, then the name
        MP4:   the 13-digit timestamp in the name (Vscan), then the file's modified date, then the name
    Files are NOT renamed: the order is only used for the run. It is printed with the reason for each step,
    and saved per exam (column sweep_files in the CSV). When a weak criterion (file date / name) decided, a
    warning is printed: check that order before trusting fetal position. --order-file writes the orders to a CSV.
Fetal position needs exactly 10 or 6 sweeps.
"""
import argparse
import csv
import datetime
import functools
import gc
import glob
import importlib.util
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
VSCAN_MM_PER_PX = 0.12                     # same default as main.py (MP4 has no pixel size)
SWEEP_RE = re.compile(r"^sweep_(\d{2})\.(dcm|mp4)$", re.I)

# ------------------------------------------------------------------------------------------------------------
# Decoding: copied from main.py (load_video_frames, load_dicom_frames, sweep_mm_per_px, sweep_fps) so the test
# sees exactly the frames the server uses. Keep in sync if main.py's decoding changes.
# ------------------------------------------------------------------------------------------------------------

def load_video_frames(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise ValueError(f"No frames could be decoded from {path}")
    return np.stack(frames)


def _dicom_to_8bit(frame, ds):
    pi = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2")).upper()
    if frame.ndim == 3:
        if pi.startswith("YBR"):
            frame = frame[..., 0]
        elif pi == "RGB":
            frame = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2GRAY) if frame.dtype == np.uint8 \
                else (frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114)
        else:
            raise ValueError(f"unsupported colour DICOM ({pi})")
    bits = int(getattr(ds, "BitsStored", 8) or 8)
    if frame.dtype != np.uint8 or bits != 8:
        f = frame.astype(np.float32)
        if bits > 8:
            f = f * (255.0 / (2 ** bits - 1))
        frame = np.clip(np.rint(f), 0, 255).astype(np.uint8)
    if pi == "MONOCHROME1":
        frame = 255 - frame
    elif "PARTIAL" in pi:
        frame = np.clip(np.rint((frame.astype(np.float32) - 16.0) * (255.0 / 219.0)), 0, 255).astype(np.uint8)
    return frame


def load_dicom_frames(path):
    import pydicom
    from pydicom.pixels import iter_pixels
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    n, rows, cols = int(getattr(ds, "NumberOfFrames", 1) or 1), int(ds.Rows), int(ds.Columns)
    out = np.empty((n, rows, cols), np.uint8)
    t = 0
    for frame in iter_pixels(str(path), as_rgb=False):
        if t >= n:
            break
        out[t] = _dicom_to_8bit(frame, ds)
        t += 1
    return out[:t]


def decode_sweep(path):
    return load_dicom_frames(path) if str(path).lower().endswith(".dcm") else load_video_frames(path)


def sweep_mm_per_px(path):
    if not str(path).lower().endswith(".dcm"):
        return VSCAN_MM_PER_PX
    import pydicom
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    for reg in ds.get("SequenceOfUltrasoundRegions") or []:
        dx, units = reg.get("PhysicalDeltaX"), reg.get("PhysicalUnitsXDirection")
        if dx is not None and float(dx) > 0 and (units is None or int(units) == 3):
            return float(dx) * 10.0
    return VSCAN_MM_PER_PX


def sweep_fps(path):
    if str(path).lower().endswith(".dcm"):
        import pydicom
        ds = pydicom.dcmread(str(path), stop_before_pixels=True)
        for tag in ("CineRate", "RecommendedDisplayFrameRate"):
            if getattr(ds, tag, None):
                return float(getattr(ds, tag))
        if getattr(ds, "FrameTime", None):
            return 1000.0 / float(ds.FrameTime)
        return None
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0
    cap.release()
    return fps if fps and fps > 0 else None


def _natural(name):
    """Name sort key, numeric-aware ("video_2" < "video_10"); " (2)" copies after the original."""
    m = re.search(r"\s\((\d+)\)(?=\.[^.]+$|$)", name)
    base = re.sub(r"\s\(\d+\)(?=\.[^.]+$|$)", "", name).lower()
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", base)] + [int(m.group(1)) if m else 0]


def _dicom_seconds(date, time_):
    """DICOM DA + TM -> seconds (same arithmetic as the app's dicomOrder.js), or None."""
    t = (time_ or "").replace(":", "")
    if not re.match(r"^\d{2}", t):
        return None
    try:
        hh, mm, ss = int(t[0:2]), int(t[2:4] or 0), float(t[4:] or 0)
    except ValueError:
        return None
    day = 0.0
    if re.fullmatch(r"\d{8}", date or ""):
        day = datetime.datetime(int(date[:4]), int(date[4:6]), int(date[6:8]), tzinfo=datetime.timezone.utc).timestamp()
    return day + hh * 3600 + mm * 60 + ss


def order_key(path):
    """{time, source, instance, mtime, name} used to put raw files in recording order."""
    name = os.path.basename(path)
    key = {"time": None, "source": None, "instance": None, "mtime": os.path.getmtime(path), "name": name, "study_date": None}
    if name.lower().endswith(".dcm"):
        try:
            import pydicom
            ds = pydicom.dcmread(path, stop_before_pixels=True)
            dt = str(ds.get("AcquisitionDateTime") or "").split("+")[0].split("-")[0]
            if re.match(r"^\d{10}", dt):
                key.update(time=_dicom_seconds(dt[:8], dt[8:]), source="AcquisitionDateTime")
            if key["time"] is None and ds.get("AcquisitionTime"):
                key.update(time=_dicom_seconds(str(ds.get("AcquisitionDate") or ""), str(ds.AcquisitionTime)), source="AcquisitionTime")
            if key["time"] is None and ds.get("ContentTime"):
                key.update(time=_dicom_seconds(str(ds.get("ContentDate") or ""), str(ds.ContentTime)), source="ContentTime")
            if key["time"] is None:
                key["source"] = None
            try:
                key["instance"] = int(ds.get("InstanceNumber"))
            except (TypeError, ValueError):
                pass
            sd = str(ds.get("StudyDate") or "")
            key["study_date"] = f"{sd[:4]}-{sd[4:6]}-{sd[6:8]}" if re.fullmatch(r"\d{8}", sd) else None
        except Exception as e:
            print(f"   WARNING: could not read the DICOM header of {name} ({e})")
    else:
        m = re.search(r"(?:^|\D)(\d{13})(?:\D|$)", name)                 # Vscan: epoch milliseconds in the name
        if m and 1e12 < int(m.group(1)) < 4e12:
            key.update(time=int(m.group(1)) / 1000.0, source="name timestamp")
    return key


def _decide(a, b):
    """(comparison, basis) for two files, in the app's order of trust."""
    if a["time"] is not None and b["time"] is not None and a["time"] != b["time"]:
        return (-1 if a["time"] < b["time"] else 1), "recording time"
    if a["instance"] is not None and b["instance"] is not None and a["instance"] != b["instance"]:
        return (-1 if a["instance"] < b["instance"] else 1), "instance number"
    if a["mtime"] != b["mtime"]:
        return (-1 if a["mtime"] < b["mtime"] else 1), "file date"
    na, nb = _natural(a["name"]), _natural(b["name"])
    return ((na > nb) - (na < nb)), "name"


def list_sweeps(folder):
    """[(number, path)] in protocol order, plus a note on how the order was found.
    Server folders (sweep_NN.dcm / .mp4): slot order, .dcm preferred over .mp4 (as main.py).
    Anything else: recording order (see the module docstring); files are not renamed."""
    by_num = {}
    for name in os.listdir(folder):
        m = SWEEP_RE.match(name)
        if m:
            n = int(m.group(1))
            if n not in by_num or m.group(2).lower() == "dcm":
                by_num[n] = os.path.join(folder, name)
    if by_num:
        return sorted(by_num.items()), {"basis": "server slot names", "study_date": None, "details": []}

    files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                   if f.lower().endswith((".dcm", ".mp4")) and not f.startswith("temp_raw_")
                   and os.path.isfile(os.path.join(folder, f)))
    if not files:
        return [], {"basis": None, "study_date": None, "details": []}
    if len({os.path.splitext(f)[1].lower() for f in files}) > 1:
        print(f"   WARNING: {folder} mixes .dcm and .mp4 files; the app never allows that. Ordering them together.")
    keys = [order_key(f) for f in files]
    keys.sort(key=functools.cmp_to_key(lambda a, b: _decide(a, b)[0]))
    rank = ["recording time", "instance number", "file date", "name"]
    used = [_decide(keys[i - 1], keys[i])[1] for i in range(1, len(keys))]
    basis = max(used, key=rank.index) if used else "single file"
    details = [f"{i + 1:2d}. {k['name']}  [{k['source'] or 'no time'}"
               + (f" {datetime.datetime.fromtimestamp(k['time'], datetime.timezone.utc).strftime('%H:%M:%S')}" if k["time"] is not None and k["source"] != "name timestamp" else "")
               + f", instance {k['instance'] if k['instance'] is not None else '-'}]"
               + (f"   <- placed by {used[i - 1]}" if i and used[i - 1] in ("file date", "name") else "")
               for i, k in enumerate(keys)]
    return ([(i + 1, os.path.join(folder, k["name"])) for i, k in enumerate(keys)],
            {"basis": basis, "study_date": next((k["study_date"] for k in keys if k["study_date"]), None), "details": details})


# ------------------------------------------------------------------------------------------------------------
# Resolution change
# ------------------------------------------------------------------------------------------------------------

def rescale(frames, scale, mode):
    """frames uint8 [T,H,W] -> (frames at this setting, mm_per_px factor)."""
    if scale == 1:
        return frames, 1.0
    t, h, w = frames.shape
    nw, nh = max(2, round(w * scale)), max(2, round(h * scale))
    small = np.empty((t, nh, nw), np.uint8)
    for i in range(t):
        small[i] = cv2.resize(frames[i], (nw, nh), interpolation=cv2.INTER_AREA)   # proper downscale (averaging)
    if mode == "native":
        return small, w / nw                                     # pixels are w/nw times bigger in mm
    back = np.empty_like(frames)
    for i in range(t):
        back[i] = cv2.resize(small[i], (w, h), interpolation=cv2.INTER_LINEAR)
    return back, 1.0


# ------------------------------------------------------------------------------------------------------------
# Models (loaded once, kept for all settings)
# ------------------------------------------------------------------------------------------------------------

def providers():
    return (["CUDAExecutionProvider", "CPUExecutionProvider"]
            if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"])


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GaEfw:
    def __init__(self):
        export = os.environ.get("EXPORT_DIR", "/app/ga_efw_model_cdss/results/deploy/export")
        repo = os.environ.get("RESEARCH_REPO_PATH", "/app/ga_efw_model_cdss")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from src.deploy.ondevice_runner_sv3 import preprocess_sweep, run_sweep, aggregate_exam
        self.pre, self.run, self.agg = preprocess_sweep, run_sweep, aggregate_exam
        def find(pat):
            hits = sorted(glob.glob(os.path.join(export, pat)))
            if not hits:
                raise FileNotFoundError(f"{pat} not found in EXPORT_DIR={export} (set EXPORT_DIR as for main.py)")
            return hits[0]
        with open(find("sv3_normalization_stats.json")) as f:
            self.stats = json.load(f)
        opts = {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested",
                "gpu_mem_limit": str(int(3.5 * 1024 ** 3))}
        prov = [("CUDAExecutionProvider", opts), "CPUExecutionProvider"] if "CUDA" in providers()[0] else ["CPUExecutionProvider"]
        self.rt = ort.InferenceSession(find("sv3_sweep_sv3.0.onnx"), providers=prov)
        self.site = os.environ.get("DEPLOYMENT_CENTER", "barcelona").strip().lower()

    def predict(self, sweeps, scan_date):
        """sweeps: list of (frames, mm_per_px)."""
        outs = []
        for frames, mm in sweeps:
            ft, mask = self.pre(frames, native_mm_per_px=mm)
            outs.append(self.run(self.rt, ft, mask))
        c = self.agg(outs, self.stats, site=self.site, scan_date=scan_date)
        return {"ga_weeks": c["ga_weeks"], "ga_days": c["ga_days"], "ga_sigma_days": c["ga_sigma_days"],
                "efw_grams": c["efw_grams"], "sga_prob": c["sga_prob"],
                "flag_uncertain": c.get("flag_uncertain"), "flag_sga": c.get("flag_sga")}


class Fetal:
    def __init__(self):
        pkg = Path(os.environ.get("POSITION_PKG_DIR", HERE / "v0.2.1"))
        if str(pkg) not in sys.path:
            sys.path.insert(0, str(pkg))
        from fetal_position import FetalPosition
        self.fp = FetalPosition(Path(os.environ.get("POSITION_MODEL_DIR", pkg / "model")), providers=providers())

    def predict(self, sweeps):
        """sweeps: list of (frames, fps)."""
        r = self.fp.predict_stream(iter(sweeps), timing=False)
        p = r["prediction"]
        return {"fetal_label": p["predicted_label"], "fetal_level": p.get("level"),
                "p_non_cephalic": p["non_cephalic_probability"],
                "fetal_adapted": (r.get("input_check") or {}).get("adapted"), "fetal_reason": r.get("reason")}


class Placenta:
    def __init__(self):
        d = Path(os.environ.get("PLACENTA_AP_DIR", HERE / "placenta_position_ap_v1"))
        sel = _load_module("rt_selector_core", d / "selector/selector_core.py")
        pos = _load_module("rt_position_core", d / "position/position_core.py")
        selector = sel.PlacentaFrameSelector(d / "selector/selector_official_holdout_v1.onnx",
                                             provider="cuda" if "CUDA" in providers()[0] else "cpu", resize_backend="pil")
        self.clf = pos.PlacentaPositionClassifier(selector, model_dir=d / "position", providers=providers(), verify_hashes=True)

    def predict(self, frames_list):
        r = self.clf.predict_patient(iter(frames_list))
        return {"placenta_class": r["predicted_class"], "p_posterior": r["posterior_probability"]}



# ------------------------------------------------------------------------------------------------------------

def scan_date_of(folder):
    m = re.search(r"_(\d{4}-\d{2}-\d{2})$", os.path.basename(os.path.normpath(folder)))
    return m.group(1) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exams", nargs="+", help="exam folders (server sweep_NN.* names, or raw exported files with any names)")
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.5, 0.25])
    ap.add_argument("--mode", choices=["native", "roundtrip", "both"], default="both")
    ap.add_argument("--models", nargs="+", choices=["ga", "fetal", "placenta"], default=["ga", "fetal", "placenta"])
    ap.add_argument("--out", default="resolution_test.csv")
    ap.add_argument("--workdir", default=None, help="where decoded sweeps are kept during the run (default: a temp dir)")
    ap.add_argument("--order-file", default=None, help="also write the sweep order used for each exam to this CSV")
    ap.add_argument("--order-only", action="store_true", help="only work out and print the sweep order (no models)")
    a = ap.parse_args()

    modes = ["native", "roundtrip"] if a.mode == "both" else [a.mode]
    scales = sorted(set(a.scales), reverse=True)
    if 1.0 not in scales:
        scales = [1.0] + scales                   # the reference is always needed

    if a.order_only:
        a.models = []
    print("Loading models:", ", ".join(a.models) or "none (--order-only)")
    models = {}
    if "ga" in a.models:
        models["ga"] = GaEfw()
    if "fetal" in a.models:
        models["fetal"] = Fetal()
    if "placenta" in a.models:
        models["placenta"] = Placenta()

    work = a.workdir or tempfile.mkdtemp(prefix="aimix_res_")
    rows, order_rows = [], []
    try:
        for exam in a.exams:
            sweeps, how = list_sweeps(exam)
            if not sweeps:
                print(f"\n{exam}: no .dcm / .mp4 sweeps, skipped")
                continue
            print(f"\n== {exam}: {len(sweeps)} sweeps, order from {how['basis']}")
            for line in how["details"]:
                print("   " + line)
            if how["basis"] in ("file date", "name"):
                print(f"   WARNING: the recording time / instance number could not separate every sweep; part of this order "
                      f"comes from the {how['basis']}. Check it before trusting the fetal-position result.")
            if len(sweeps) not in (6, 10):
                print(f"   NOTE: {len(sweeps)} sweeps; fetal position needs exactly 10 or 6 (it will report not_available).")
            for n, path in sweeps:
                order_rows.append({"exam": os.path.basename(os.path.normpath(exam)), "slot": n,
                                   "file": os.path.basename(path), "order_basis": how["basis"]})
            if a.order_only:
                continue
            # Decode each sweep ONCE; keep it on disk so only one sweep is in RAM at a time
            cached = []
            for n, path in sweeps:
                t0 = time.perf_counter()
                arr = decode_sweep(path)
                npy = os.path.join(work, f"{abs(hash(exam))}_{n:02d}.npy")
                np.save(npy, arr)
                cached.append((npy, sweep_mm_per_px(path), sweep_fps(path), arr.shape))
                print(f"   sweep {n:02d}: {arr.shape[0]} frames {arr.shape[2]}x{arr.shape[1]} decoded in {time.perf_counter() - t0:.1f}s")
                del arr

            for scale in scales:
                for mode in (["reference"] if scale == 1.0 else modes):
                    row = {"exam": os.path.basename(os.path.normpath(exam)), "scale": scale, "mode": mode,
                           "order_basis": how["basis"], "sweep_files": " | ".join(os.path.basename(p) for _, p in sweeps)}

                    def load(i):
                        npy, mm, fps, _ = cached[i]
                        frames, factor = rescale(np.load(npy), scale, "native" if mode == "reference" else mode)
                        return frames, mm * factor, fps

                    first = load(0)[0]
                    row["frame_size"] = f"{first.shape[2]}x{first.shape[1]}"
                    row["decoded_mb_per_frame"] = round(first[0].nbytes / 1e6, 3)
                    del first

                    for name in a.models:
                        t0 = time.perf_counter()
                        try:
                            if name == "ga":
                                res = models["ga"].predict(((f, mm) for f, mm, _ in (load(i) for i in range(len(cached)))),
                                                           scan_date_of(exam) or how["study_date"])
                            elif name == "fetal":
                                res = models["fetal"].predict((f, fps) for f, _, fps in (load(i) for i in range(len(cached))))
                            else:
                                res = models["placenta"].predict(f for f, _, _ in (load(i) for i in range(len(cached))))
                            row.update(res)
                        except Exception as e:
                            row[f"{name}_error"] = f"{type(e).__name__}: {e}"
                            print(f"   [{scale} {mode}] {name} failed: {e}")
                        row[f"{name}_seconds"] = round(time.perf_counter() - t0, 2)
                        gc.collect()
                    rows.append(row)
                    print(f"   scale {scale:<5} {mode:<9} {row['frame_size']:>10} | "
                          + " | ".join(f"{k}={row[k]:.3f}" if isinstance(row.get(k), float) else f"{k}={row.get(k)}"
                                       for k in ("ga_weeks", "efw_grams", "p_non_cephalic", "fetal_level", "p_posterior", "placenta_class")
                                       if k in row))
    finally:
        if not a.workdir:
            shutil.rmtree(work, ignore_errors=True)

    if a.order_file and order_rows:
        with open(a.order_file, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(order_rows[0]))
            w.writeheader()
            w.writerows(order_rows)
        print(f"\nSweep orders: {a.order_file}")
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"\nAll results: {a.out}")

    # ---- summary: change from the full-resolution reference of the same exam --------------------------------
    ref = {r["exam"]: r for r in rows if r["mode"] == "reference"}
    print("\nChange from full resolution (mean |difference| over exams; 'same' = share of exams with the same class)")
    hdr = f"{'scale':>6} {'mode':<9} {'n':>3} | {'GA days':>8} {'EFW %':>7} {'SGA prob':>9} | {'fetal same':>10} {'p_noncep':>9} | {'plac same':>9} {'p_post':>7} | {'time vs ref':>11}"
    print(hdr)
    print("-" * len(hdr))
    for scale in scales[1:]:
        for mode in modes:
            sel = [r for r in rows if r["scale"] == scale and r["mode"] == mode and r["exam"] in ref]
            if not sel:
                continue

            def mean_abs(key, rel=False, mult=1.0):
                d = [abs(r[key] - ref[r["exam"]][key]) / (abs(ref[r["exam"]][key]) if rel else 1) * mult
                     for r in sel if isinstance(r.get(key), (int, float)) and isinstance(ref[r["exam"]].get(key), (int, float))
                     and (not rel or ref[r["exam"]][key])]
                return f"{np.mean(d):.3f}" if d else "-"

            def same(key):
                d = [r.get(key) == ref[r["exam"]].get(key) for r in sel if r.get(key) is not None and ref[r["exam"]].get(key) is not None]
                return f"{np.mean(d):.0%}" if d else "-"

            t = [sum(r.get(f"{m}_seconds", 0) for m in a.models) / max(1e-9, sum(ref[r["exam"]].get(f"{m}_seconds", 0) for m in a.models))
                 for r in sel]
            print(f"{scale:>6} {mode:<9} {len(sel):>3} | {mean_abs('ga_days'):>8} {mean_abs('efw_grams', rel=True, mult=100):>7} "
                  f"{mean_abs('sga_prob'):>9} | {same('fetal_level'):>10} {mean_abs('p_non_cephalic'):>9} | "
                  f"{same('placenta_class'):>9} {mean_abs('p_posterior'):>7} | {np.mean(t):>10.2f}x")


if __name__ == "__main__":
    main()
