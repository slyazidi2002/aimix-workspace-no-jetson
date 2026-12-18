"""Reference host-side pipeline for the safety-v3 on-device bundle (numpy + onnxruntime only; mirrors src/safety_v3/predict.py exactly).

  preprocess_sweep(raw [T,H,W] uint8 grey, native_mm_per_px) -> frames [1,24,3,384,576] float32 in [0,1], mask [1,24] bool
      1. 24 frames uniformly spaced in time: every frame if T <= 24, else indices floor(i*T/24), i = 0..23
      2. letterbox to 384x576: scale to fit (never crop), centre zero-pad (cv2.INTER_AREA when shrinking)
      3. scale normalisation to 0.60 mm/px: resize the letterboxed frames by (native_mm_per_px / letterbox scale) / 0.60, then centre crop or
         zero-pad back to 384x576. native_mm_per_px is the spacing of the frames before letterboxing. This is exactly what training did: the
         training npz frames are all 768x896 (letterbox scale 0.5) and were resized by native_mm_per_px / 0.30, i.e. to 0.60 mm/px.
      4. /255, grey replicated to 3 channels; mask True for real frames, False for padding
  run_sweep(session, frames, mask) -> the 9 normalised sweep outputs
  aggregate_exam(sweeps, stats, site) -> GA and EFW with sigma_T, per-site conformal intervals, SGA/LGA probabilities and referral flags
Exam rules (one exam = all sweeps of one visit): GA = mean of sweep GAs; EFW = exp(mean log sweep EFW); sigma_T^2 = mean(aleatoric) +
mean(within) + variance of the sweep predictions (ddof 1; 0 for a single sweep); interval = point +- multiplier(site) * sigma_T.
"""
from __future__ import annotations
import json, math
import numpy as np

OUTS = ["z_ga", "aleatoric_ga", "within_ga", "z_efw", "aleatoric_efw", "within_efw", "growth_z", "logvar_growth", "ord_score"]


def uniform_indices(t: int, k: int = 24) -> np.ndarray:
    return np.arange(t) if t <= k else np.floor(np.arange(k) * t / k).astype(int)


def preprocess_sweep(raw: np.ndarray, native_mm_per_px: float, k: int = 24, h: int = 384, w: int = 576, target_mm_per_px: float = 0.60):
    # target_mm_per_px is fixed by the model (0.60 for every device; do not change). native_mm_per_px is device/setting-specific:
    # the physical size of one pixel of `raw` as passed in (probe SDK / DICOM pixel spacing, or depth in mm / depth-range height in px).
    import cv2
    fr = raw[uniform_indices(raw.shape[0], k)]; T, H, W = fr.shape; s = min(h / H, w / W); nh, nw = max(1, round(H * s)), max(1, round(W * s))
    lb = np.zeros((T, h, w), np.uint8); y0, x0 = (h - nh) // 2, (w - nw) // 2
    for t in range(T): lb[t, y0:y0 + nh, x0:x0 + nw] = cv2.resize(fr[t], (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    factor = (native_mm_per_px / s) / target_mm_per_px                  # mm/px after letterboxing, relative to the 0.60 mm/px target
    if abs(factor - 1.0) >= 0.01:
        rh, rw = max(1, round(h * factor)), max(1, round(w * factor)); out = np.zeros((T, h, w), np.uint8)
        sy, sx, dy, dx = max(0, (rh - h) // 2), max(0, (rw - w) // 2), max(0, (h - rh) // 2), max(0, (w - rw) // 2); hh, ww = min(rh, h), min(rw, w)
        for t in range(T): r = cv2.resize(lb[t], (rw, rh), interpolation=cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR); out[t, dy:dy + hh, dx:dx + ww] = r[sy:sy + hh, sx:sx + ww]
        lb = out
    frames = np.zeros((1, k, 3, h, w), np.float32); mask = np.zeros((1, k), bool)
    frames[0, :T] = (lb.astype(np.float32) / 255.0)[:, None]; mask[0, :T] = True
    return frames, mask


def run_sweep(session, frames: np.ndarray, mask: np.ndarray) -> dict:
    return {k: float(v.reshape(-1)[0]) for k, v in zip(OUTS, session.run(None, {"frames": frames, "mask": mask}))}


def aggregate_exam(sweeps: list, stats: dict, site: str = "other", scan_date: str | None = None) -> dict:
    gs, es = stats["ga_std"], stats["efw_logstd"]
    ga = np.array([s["z_ga"] * gs + stats["ga_mean"] for s in sweeps]); lefw = np.array([s["z_efw"] * es + stats["efw_logmean"] for s in sweeps]); efw = np.exp(lefw)
    al_ga = np.mean([s["aleatoric_ga"] for s in sweeps]) * gs ** 2; wi_ga = np.mean([s["within_ga"] for s in sweeps]) * gs ** 2
    al_efw = np.mean([s["aleatoric_efw"] * es ** 2 * e ** 2 for s, e in zip(sweeps, efw)]); wi_efw = np.mean([s["within_efw"] * es ** 2 * e ** 2 for s, e in zip(sweeps, efw)])
    n = len(sweeps); be_ga = float(np.var(ga, ddof=1)) if n > 1 else 0.0; be_efw = float(np.var(efw, ddof=1)) if n > 1 else 0.0
    sig_ga = math.sqrt(al_ga + wi_ga + be_ga); sig_efw = math.sqrt(al_efw + wi_efw + be_efw)
    ga_e, efw_e = float(ga.mean()), float(np.exp(lefw.mean()))
    site_key = site if site in (stats.get("conformal_multiplier_95") or {}) and stats["conformal_multiplier_95"][site] is not None else "pooled"
    m95 = (stats.get("conformal_multiplier_95") or {}).get(site_key); m80 = (stats.get("conformal_multiplier_80") or {}).get(site_key)
    gz = float(np.mean([s["growth_z"] for s in sweeps])); gsd = math.sqrt(max(float(np.mean([math.exp(s["logvar_growth"]) for s in sweeps])), 1e-6))
    sc = float(np.mean([s["ord_score"] for s in sweeps])); b1, b2 = stats["ord_bias"]; sig = lambda x: 1 / (1 + math.exp(-x))
    sga_p = 0.5 * math.erfc(-((stats["growth_z_sga_cut"] - gz) / gsd) / math.sqrt(2))
    r = dict(n_sweeps=n, ga_days=ga_e, ga_weeks=ga_e / 7, ga_sigma_days=sig_ga, ga_components_days2=dict(aleatoric=al_ga, within=wi_ga, between=be_ga),
             efw_grams=efw_e, efw_sigma_grams=sig_efw, growth_z=gz, sga_prob=sga_p, sga_prob_ord=1 - sig(sc - b1), lga_prob_ord=sig(sc - b2), site_calibration=site_key)
    if m95 is not None:
        r.update(ga_interval95=[ga_e - m95["GA"] * sig_ga, ga_e + m95["GA"] * sig_ga], efw_interval95=[efw_e - m95["EFW"] * sig_efw, efw_e + m95["EFW"] * sig_efw])
    if m80 is not None:
        r.update(ga_interval80=[ga_e - m80["GA"] * sig_ga, ga_e + m80["GA"] * sig_ga], efw_interval80=[efw_e - m80["EFW"] * sig_efw, efw_e + m80["EFW"] * sig_efw])
    if scan_date is not None and m95 is not None:                       # EDD = scan date + (280 - GA) days; the range follows the GA interval
        import datetime as _dt
        d0 = _dt.date.fromisoformat(scan_date); edd = lambda g: (d0 + _dt.timedelta(days=round(280 - g))).isoformat()
        r.update(edd=edd(ga_e), edd_range95=[edd(r["ga_interval95"][1]), edd(r["ga_interval95"][0])])
    rr = stats.get("referral_rules") or {}
    if rr:
        cut = rr.get("ga_sigma_cutoff_days", {}).get(site_key); thr = rr.get("sga_threshold", {}).get(site_key)
        # SGA gate on the predicted GA, chosen on out-of-fold development data and evaluated as deployed (DECISIONS.md 2026-10-13); None = no gate.
        # Bundles before sv3.1 had no such field and hard-coded 154 d here.
        gate = rr.get("sga_gate_min_pred_ga_days", 154)
        r["flag_uncertain"] = bool(cut is not None and sig_ga > cut); r["flag_sga"] = bool(thr is not None and (gate is None or ga_e >= gate) and sga_p > thr)
        r["flag_refer"] = r["flag_uncertain"]                             # referral uses the GA uncertainty only; flag_sga is research-only, logged and not acted on (DECISIONS.md 2026-11-09)
        r["ga_confidence"] = "low" if r["flag_uncertain"] else "high"     # GA-based: low = sigma_T above the site referral cutoff
    return r


if __name__ == "__main__":
    import argparse, onnxruntime as ort
    p = argparse.ArgumentParser(); p.add_argument("--onnx", required=True); p.add_argument("--stats", required=True); p.add_argument("--parity", required=True); a = p.parse_args()
    st = json.load(open(a.stats)); d = np.load(a.parity); s = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    fr = (d["frames_uint8"].astype(np.float32) / 255.0)[None, :, None].repeat(3, axis=2); out = run_sweep(s, fr, d["mask"][None])
    err = max(abs(out[k] - float(v)) for k, v in zip(OUTS, d["expected"])); print(f"parity max abs err {err:.2e} ({'PASS' if err < float(d['atol']) else 'FAIL'})")
    print(json.dumps(aggregate_exam([out], st, "pooled", scan_date="2026-10-07"), indent=1))
