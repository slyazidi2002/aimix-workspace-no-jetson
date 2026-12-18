"""End-to-end benchmark of the GA/EFW safety-v3 vision stage on the JETSON, replicating main.py (_compute_session_impl, "TIMER 1: VISION").

Same processing and computing as the backend, so the card it prints is the card the backend would produce for the same session folder:
  sweep_NN.mp4 (slot order; any .mp4 if none follow the contract) -> pixel spacing from the sibling sweep_NN.dcm (SequenceOfUltrasoundRegions[0]
  .PhysicalDeltaX x 10) else VSCAN_MM_PER_PX=0.12 -> load_video_frames (OpenCV grey, NO downscale) -> preprocess_sweep -> run_sweep
  (ort.InferenceSession, CUDAExecutionProvider {HEURISTIC, kSameAsRequested, 3.5 GB} then CPU, default session options as load_vision()) ->
  aggregate_exam(site=DEPLOYMENT_CENTER lower-cased, scan_date) -> same site/SGA warnings and REFER/CONTINUE_CARE decision.
Imports come from RESEARCH_REPO_PATH (default /app/ga_efw_model_cdss) and files from EXPORT_DIR, exactly as main.py.

Reports what bench_sv3.py reports (graph params/size, sweep latency median/p90, heads-only latency, peak RSS with 1 and 5 models, derived per-exam
times for 6 and 10 sweeps: ours / MC dropout / TTA / ensemble) but measured on REAL sweeps, plus per-stage end-to-end times, RAM (process and
system-wide, the Jetson has unified memory) and the exam card. Use --reference-card card_android.json to diff against the Android run.

    python benchmark_jetson_sv3.py --sweeps-dir /app/sessions/<patient> --label jetson_nano --out edge_bench_sv3_e2e.jsonl --card-out card_jetson.json
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")

import argparse
import gc
import glob
import json
import platform
import re
import shutil
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort
import psutil

try:
    import resource
except ImportError:  # not available on every Python-on-Android flavour
    resource = None

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_REPO_PATH = os.environ.get("RESEARCH_REPO_PATH", "/app/ga_efw_model_cdss")
EXPORT_DIR = os.environ.get("EXPORT_DIR", "/app/ga_efw_model_cdss/results/deploy/export")
for _p in (RESEARCH_REPO_PATH, CURRENT_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from src.deploy.ondevice_runner_sv3 import preprocess_sweep, run_sweep, aggregate_exam  # same import as main.py

VSCAN_MM_PER_PX = 0.12  # same constant as main.py (16 cm depth / 1375 px on the A21)


# ---------------------------------------------------------------- memory
def current_rss_mb():
    try:
        return psutil.Process().memory_info().rss / 1048576
    except Exception:
        try:
            with open("/proc/self/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1024
        except Exception:
            pass
    return 0.0


def system_used_mb():
    """Whole-system used memory (Jetson CPU+GPU share one pool, so process RSS alone under-reports GPU allocations)."""
    try:
        vm = psutil.virtual_memory()
        return (vm.total - vm.available) / 1048576
    except Exception:
        return 0.0


def peak_rss_mb():
    """Process high-water mark (like bench_sv3.py); falls back to the sampled peak where getrusage is missing."""
    if resource is None:
        return float("nan")
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024 / 1024 if platform.system() == "Darwin" else r / 1024


class MemoryMonitor:
    """Polls RSS at 20 Hz to catch spikes between stages."""

    def __init__(self):
        self.peak = 0.0
        self.peak_sys = 0.0
        self._run = False
        self._t = None

    def _poll(self):
        while self._run:
            self.peak = max(self.peak, current_rss_mb())
            self.peak_sys = max(self.peak_sys, system_used_mb())
            time.sleep(0.05)

    def start(self):
        gc.collect()
        self.peak = current_rss_mb()
        self.peak_sys = system_used_mb()
        self._run = True
        self._t = threading.Thread(target=self._poll, daemon=True)
        self._t.start()

    def stop(self):
        self._run = False
        if self._t:
            self._t.join()
        self.peak = max(self.peak, current_rss_mb())
        return self.peak


def load_video_frames(path):
    """Identical to main.py: decode to [T,H,W] uint8 grey."""
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise ValueError(f"No frames could be decoded from {path}")
    return np.stack(frames)


def native_mm_per_px(video_path, default):
    """DICOM sidecar PhysicalDeltaX (cm->mm) as in main.py, else the default."""
    dcm = os.path.splitext(video_path)[0] + ".dcm"
    if os.path.exists(dcm):
        try:
            import pydicom
            ds = pydicom.dcmread(dcm, stop_before_pixels=True)
            seq = ds.get("SequenceOfUltrasoundRegions", [{}])[0]
            return float(seq.get("PhysicalDeltaX", 1e10)) * 10.0, "dicom"
        except Exception as e:
            print(f"  WARNING: cannot parse DICOM spacing for {dcm} ({e}); using default {default}")
    return default, "default"


# ---------------------------------------------------------------- main.py replicas
def find_one(pattern):
    """_find_one() of main.py."""
    m = sorted(glob.glob(os.path.join(EXPORT_DIR, pattern)))
    if not m:
        raise FileNotFoundError(f"No file matching {pattern!r} in {EXPORT_DIR}")
    if len(m) > 1:
        print(f"WARNING: multiple files match {pattern!r}, using {m[0]}: {m}")
    return m[0]


def session_files(patient_path):
    """Contract names sweep_NN.mp4 in slot order; fall back to any .mp4 (as main.py)."""
    names = sorted(f for f in os.listdir(patient_path) if re.fullmatch(r"sweep_\d{2}\.mp4", f))
    if not names:
        names = sorted(f for f in os.listdir(patient_path) if f.endswith(".mp4"))
    return [os.path.join(patient_path, f) for f in names]


def make_session(path, threads=None, cuda=True):
    """load_vision() of main.py: CUDA (HEURISTIC / kSameAsRequested / 3.5 GB) then CPU, default session options.
    --threads, if given, only sets intra_op threads (affects the CPU fallback / CPU ops)."""
    cuda_opts = {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": str(int(3.5 * 1024 * 1024 * 1024))}
    providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"] if cuda else ["CPUExecutionProvider"]
    o = None
    if threads:
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
    return ort.InferenceSession(path, o, providers=providers) if o is not None else ort.InferenceSession(path, providers=providers)


def pct(v, q):
    return float(np.percentile(v, q))


def sync_cuda():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps-dir", required=True, help="session folder with sweep_NN.mp4 (+ sweep_NN.dcm), as in main.py")
    ap.add_argument("--n-sweeps", type=int, default=10)
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--heads", default=None)
    ap.add_argument("--stats", default=None)
    ap.add_argument("--threads", type=int, default=None, help="intra-op threads (default: ORT default, as main.py)")
    ap.add_argument("--cpu-only", action="store_true", help="skip CUDA (to compare against the CPU numbers)")
    ap.add_argument("--site", default=os.environ.get("DEPLOYMENT_CENTER", "barcelona"))
    ap.add_argument("--scan-date", default=None, help="request.patient_date, YYYY-MM-DD (optional)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="edge_bench_sv3_e2e.jsonl")
    ap.add_argument("--card-out", default=None)
    ap.add_argument("--reference-card", default=None)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--t-mc", type=int, default=30)
    ap.add_argument("--t-tta", type=int, default=8)
    ap.add_argument("--ensemble", type=int, default=5)
    a = ap.parse_args()

    print("=" * 66 + "\n   GA/EFW sv3 END-TO-END BENCHMARK (JETSON, main.py vision stage)\n" + "=" * 66)
    sweeps = session_files(a.sweeps_dir)[: a.n_sweeps]
    if not sweeps:
        print("[ERROR] no .mp4 sweeps in", a.sweeps_dir)
        return 1
    print(f"[1/5] {len(sweeps)} sweep(s) from {a.sweeps_dir}:", ", ".join(os.path.basename(s) for s in sweeps))

    onnx_path = a.onnx or find_one("sv3_sweep_sv3.0.onnx")
    stats_path = a.stats or find_one("sv3_normalization_stats.json")
    try:
        heads_path = a.heads or find_one("sv3_heads_only_sv3.0.onnx")
    except FileNotFoundError:
        heads_path = None
        print("  (heads-only graph not found: heads_ms_median / MC-dropout estimate omitted)")
    with open(stats_path) as f:
        normalization_stats = json.load(f)
    CENTER = a.site.strip().lower()          # as main.py
    print(f"[2/5] graph={os.path.basename(onnx_path)} stats={os.path.basename(stats_path)} CENTER={CENTER}")

    baseline, baseline_sys = current_rss_mb(), system_used_mb()
    t0 = time.perf_counter()
    ga_efw_runtime = make_session(onnx_path, a.threads, cuda=not a.cpu_only)
    load_s = time.perf_counter() - t0
    active = ga_efw_runtime.get_providers()
    rss_loaded, sys_loaded = current_rss_mb(), system_used_mb()
    print(f"      providers active={active}; loaded in {load_s:.2f}s; RSS {baseline:.0f}->{rss_loaded:.0f} MB, system used {baseline_sys:.0f}->{sys_loaded:.0f} MB")

    # ---- [3/5] exactly the loop of main.py, timed per stage
    print("[3/5] End-to-end pass (decode -> preprocess -> inference -> aggregate)")
    mon = MemoryMonitor()
    mon.start()
    t_exam = time.perf_counter()
    st = dict(decode=0.0, preprocess=0.0, inference=0.0)
    per_sweep, sweep_results, tensors = [], [], []
    for vf in sweeps:
        mm_per_px, mm_src = native_mm_per_px(vf, VSCAN_MM_PER_PX)
        t = time.perf_counter()
        raw_vid_array = load_video_frames(vf)
        t_dec = time.perf_counter() - t
        t = time.perf_counter()
        frames_tensor, mask_tensor = preprocess_sweep(raw_vid_array, native_mm_per_px=mm_per_px)
        t_pre = time.perf_counter() - t
        t = time.perf_counter()
        sweep_out = run_sweep(ga_efw_runtime, frames_tensor, mask_tensor)
        sync_cuda()
        t_inf = time.perf_counter() - t
        st["decode"] += t_dec
        st["preprocess"] += t_pre
        st["inference"] += t_inf
        sweep_results.append(sweep_out)
        tensors.append((frames_tensor, mask_tensor))
        per_sweep.append(dict(sweep=os.path.basename(vf), frames=int(raw_vid_array.shape[0]), hw=[int(raw_vid_array.shape[1]), int(raw_vid_array.shape[2])],
                              mm_per_px=mm_per_px, mm_src=mm_src, decode_s=t_dec, preprocess_s=t_pre, inference_s=t_inf, z_ga=sweep_out["z_ga"], z_efw=sweep_out["z_efw"]))
        print(f"  {os.path.basename(vf)}: {raw_vid_array.shape[0]}f {raw_vid_array.shape[2]}x{raw_vid_array.shape[1]} mm/px={mm_per_px:.4f}({mm_src}) "
              f"dec {t_dec:.2f}s pre {t_pre:.2f}s inf {t_inf:.2f}s")
        del raw_vid_array
    t = time.perf_counter()
    card = aggregate_exam(sweep_results, normalization_stats, site=CENTER, scan_date=a.scan_date)
    st["aggregate"] = time.perf_counter() - t
    exam_s = time.perf_counter() - t_exam
    pipe_peak, pipe_peak_sys = mon.stop(), mon.peak_sys

    # same warnings / decision as main.py
    site_calibration = card.get("site_calibration")
    sga_threshold = ((normalization_stats.get("referral_rules") or {}).get("sga_threshold") or {}).get(site_calibration)
    if site_calibration != CENTER:
        print(f"WARNING: DEPLOYMENT_CENTER={CENTER!r} has no calibration in the stats file; using {site_calibration!r}. SGA threshold: {sga_threshold}.")
    if sga_threshold is None:
        print(f"WARNING: site {site_calibration!r} has no SGA threshold, so flag_sga will never be set (sga_prob={card['sga_prob']:.3f}).")
    elif card["ga_days"] < 154:
        print(f"NOTE: GA {card['ga_days']:.0f} d is under 154 d (22 wk): the SGA flag is not applied (sga_prob={card['sga_prob']:.3f}, threshold={sga_threshold:.3f}).")
    action_str = "REFER" if card["flag_refer"] else "CONTINUE_CARE"
    reasons = [r for r, f in (("high uncertainty in gestational age estimate", card["flag_uncertain"]), ("suspected small for gestational age (SGA)", card["flag_sga"])) if f]
    reasons_str = ", ".join(reasons) if reasons else "none"

    # ---- [4/5] latency statistics on the real preprocessed sweeps
    print("[4/5] Latency statistics (real preprocessed sweeps)")
    for _ in range(a.warmup):
        ga_efw_runtime.run(None, {"frames": tensors[0][0], "mask": tensors[0][1]})
    lat = []
    for _ in range(a.runs):
        for fr, mk in tensors:
            t = time.perf_counter()
            ga_efw_runtime.run(None, {"frames": fr, "mask": mk})
            sync_cuda()
            lat.append((time.perf_counter() - t) * 1000)
    sweep_ms, sweep_p90 = float(np.median(lat)), pct(lat, 90)
    head_ms = None
    if heads_path:
        h = make_session(heads_path, a.threads, cuda=not a.cpu_only)
        feat = np.random.default_rng(0).standard_normal((1, 24, 960)).astype(np.float32)
        mk1 = np.ones((1, 24), bool)
        for _ in range(a.warmup):
            h.run(None, {"features": feat, "mask": mk1})
        hl = []
        for _ in range(max(10, a.runs * 5)):
            t = time.perf_counter()
            h.run(None, {"features": feat, "mask": mk1})
            hl.append((time.perf_counter() - t) * 1000)
        head_ms = float(np.median(hl))
        del h

    # ---- [5/5] memory with 1 vs N models (each CUDA session reserves up to 3.5 GB: may not fit on a 4 GB Nano -> reported, not fatal)
    print(f"[5/5] Memory with 1 and {a.ensemble} models")
    rss1, sys1 = peak_rss_mb(), system_used_mb()
    rss5 = sys5 = None
    ens_error = None
    ens = []
    try:
        for _ in range(a.ensemble - 1):
            ens.append(make_session(onnx_path, a.threads, cuda=not a.cpu_only))
        for e in ens:
            e.run(None, {"frames": tensors[0][0], "mask": tensors[0][1]})
        rss5, sys5 = peak_rss_mb(), system_used_mb()
    except Exception as e:
        ens_error = str(e)[:300]
        print("  ensemble did not fit / failed:", ens_error)
    del ens
    gc.collect()

    try:
        import onnx
        g = onnx.load(onnx_path)
        n_par = int(sum(int(np.prod(t.dims)) for t in g.graph.initializer))
        del g
    except Exception:
        n_par = None

    per = lambda n: dict(ours_sigmaT_s=n * sweep_ms / 1000,
                         mc_dropout_s=(n * (sweep_ms + a.t_mc * head_ms) / 1000) if head_ms is not None else None,
                         tta_s=n * a.t_tta * sweep_ms / 1000, ensemble_s=n * a.ensemble * sweep_ms / 1000)
    rec = dict(label=a.label, machine=platform.machine(), system=platform.system(), ort=ort.__version__, threads=a.threads, cpu_count=os.cpu_count(),
               providers_active=active, params=n_par, onnx_mb=os.path.getsize(onnx_path) / 1e6, n_sweeps=len(sweeps),
               sweep_ms_median=sweep_ms, sweep_ms_p90=sweep_p90, heads_ms_median=head_ms,
               peak_rss_mb_1_model=rss1, peak_rss_mb_5_models=rss5, system_used_mb_1_model=sys1, system_used_mb_5_models=sys5, ensemble_error=ens_error,
               per_exam_6_sweeps=per(6), per_exam_10_sweeps=per(10), t_mc=a.t_mc, t_tta=a.t_tta, ensemble=a.ensemble,
               e2e=dict(model_load_s=load_s, exam_wall_s=exam_s, s_per_sweep=exam_s / len(sweeps), stage_s=st, baseline_rss_mb=baseline, baseline_system_used_mb=baseline_sys,
                        rss_after_load_mb=rss_loaded, system_used_after_load_mb=sys_loaded, pipeline_peak_rss_mb=pipe_peak, pipeline_peak_system_used_mb=pipe_peak_sys,
                        net_rss_mb=pipe_peak - baseline, net_system_mb=pipe_peak_sys - baseline_sys, per_sweep=per_sweep),
               decision=dict(action=action_str, reasons=reasons_str, site_calibration=site_calibration, sga_threshold=sga_threshold), card=card)
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    if a.card_out:
        with open(a.card_out, "w") as f:
            json.dump(card, f, indent=2)

    print("\n" + "=" * 66 + "\n                     BENCHMARK RESULTS\n" + "=" * 66)
    print(f" Providers active        : {active}   threads={a.threads or 'default'}")
    print(f" Graph                   : {n_par if n_par is not None else 'n/a'} params, {rec['onnx_mb']:.1f} MB")
    print(f" Sweep latency (ONNX)    : median {sweep_ms:.0f} ms, p90 {sweep_p90:.0f} ms" + (f" | heads-only {head_ms:.1f} ms" if head_ms is not None else ""))
    print(f" Peak RSS (high-water)   : 1 model {rss1:.0f} MB | {a.ensemble} models " + (f"{rss5:.0f} MB" if rss5 is not None else "FAILED"))
    print(f" System used (unified)   : 1 model {sys1:.0f} MB | {a.ensemble} models " + (f"{sys5:.0f} MB" if sys5 is not None else "FAILED"))
    print(f" E2E exam ({len(sweeps)} sweeps)     : {exam_s:.2f} s ({exam_s / len(sweeps):.2f} s/sweep); process RAM base {baseline:.0f} -> peak {pipe_peak:.0f} MB; "
          f"system {baseline_sys:.0f} -> {pipe_peak_sys:.0f} MB")
    print(" Stage totals            : " + ", ".join(f"{k} {v:.2f}s" for k, v in st.items()))
    for n, key in ((6, "per_exam_6_sweeps"), (10, "per_exam_10_sweeps")):
        d = rec[key]
        mc = f"{d['mc_dropout_s']:.1f}" if d["mc_dropout_s"] is not None else "n/a"
        print(f" Derived {n:>2} sweeps (inference only): ours {d['ours_sigmaT_s']:.1f}s | MC-dropout {mc}s | TTA {d['tta_s']:.1f}s | ensemble {d['ensemble_s']:.1f}s")
    print("-" * 66)
    print(f" GA   : {card['ga_weeks']:.1f} wk ({card['ga_days']:.1f} d) +-{card['ga_sigma_days']:.1f} d")
    print(f" EFW  : {card['efw_grams']:.0f} g +-{card['efw_sigma_grams']:.0f} g")
    print(f" SGA p: {card['sga_prob']:.3f}   site calibration: {site_calibration}")
    print(f" Decision (as backend): {action_str}   reasons: {reasons_str}")

    if a.reference_card and os.path.exists(a.reference_card):
        ref = json.load(open(a.reference_card))
        print("-" * 66 + f"\n Diff vs {a.reference_card}:")
        for k in ("ga_days", "efw_grams", "ga_sigma_days", "efw_sigma_grams", "sga_prob", "growth_z"):
            if k in ref and k in card:
                print(f"   {k:<16} this {card[k]:>10.4f}  ref {ref[k]:>10.4f}  delta {card[k] - ref[k]:+.4f}")
        for k in ("flag_uncertain", "flag_sga", "flag_refer"):
            if k in ref:
                print(f"   {k:<16} this {card.get(k)}  ref {ref[k]}  {'OK' if card.get(k) == ref[k] else 'DIFFERENT'}")
    print("=" * 66 + f"\nJSON record appended to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
