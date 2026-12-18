#!/usr/bin/env python3
"""fetal_position_v0.2.4 CLI -- thin wrapper around the numpy API (fetal_position.py). Same arguments and JSON as v0.2.

    predict_onnx.py --session-dir /data/session123 --output result.json   # folder of 10 or 6 numbered .mp4 sweeps
    predict_onnx.py --npz exam.npz --output result.json                  # arrays sweep_01 .. sweep_NN [T, H, W] uint8
    predict_onnx.py --check-test-vectors                                  # install check (exit 0 = OK)

The mp4 route decodes every frame to grayscale and calls the same API as an integration would (decode -> arrays).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fetal_position import FetalPosition, not_available  # noqa: E402
from fetal_position_v2 import FetalPositionV2  # noqa: E402

SWEEP_NUMBER_RE = re.compile(r"(\d+)(?=\.\w+$)")
NPZ_KEY_RE = re.compile(r"sweep_(\d+)$")


def npz_sweeps(names: list[str]) -> tuple[list[str], str | None]:
    """Keys sweep_<n> (any zero padding) must number 1..N contiguously with N = 10 or 6 (as discover_sweeps for mp4)."""
    numbered = [(k, NPZ_KEY_RE.match(k)) for k in names if k.startswith("sweep_")]
    if any(m is None for _, m in numbered):
        return [], f"could not parse a sweep number from key(s): {[k for k, m in numbered if m is None]}"
    if len(numbered) not in (10, 6):
        return [], f"expected 10 (5x5 protocol) or 6 (3x3 protocol) sweep arrays, found {len(numbered)}"
    numbered = sorted(((k, int(m.group(1))) for k, m in numbered), key=lambda t: t[1])
    if [n for _, n in numbered] != list(range(1, len(numbered) + 1)):
        return [], f"sweep numbers are not a contiguous 1..{len(numbered)} sequence: got {[n for _, n in numbered]}"
    return [k for k, _ in numbered], None


def discover_sweeps(session_dir: Path) -> tuple[list[Path], str | None]:
    """Exactly 10 or 6 numbered .mp4 files (any letter case), contiguous 1..N (as v0.2)."""
    files = sorted(p for p in session_dir.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    numbered = [(p, SWEEP_NUMBER_RE.search(p.name)) for p in files]
    if any(m is None for _, m in numbered):
        return [], f"could not parse a sweep number from filename(s): {[p.name for p, m in numbered if m is None]}"
    if len(numbered) not in (10, 6):
        return [], f"expected 10 (5x5 protocol) or 6 (3x3 protocol) sweep files, found {len(numbered)}"
    numbered = sorted(((p, int(m.group(1))) for p, m in numbered), key=lambda t: t[1])
    if [n for _, n in numbered] != list(range(1, len(numbered) + 1)):
        return [], f"sweep numbers are not a contiguous 1..{len(numbered)} sequence: got {[n for _, n in numbered]}"
    return [p for p, _ in numbered], None


def decode_gray(path: Path) -> tuple[np.ndarray, float | None]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    fps, frames = cap.get(cv2.CAP_PROP_FPS) or None, []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    return (np.stack(frames) if frames else np.zeros((0, 1, 1), np.uint8)), fps


def check_test_vectors(model_dir: Path) -> bool:
    fp, tv, ok = FetalPositionV2(model_dir), HERE / "test_vectors", True
    for e in json.loads((tv / "expected.json").read_text()):
        d = np.load(tv / e["file"])
        r = fp.predict([{"embeddings": d[f"emb_{i}"], "is_black": d[f"black_{i}"]} for i in range(int(d["n_sweeps"]))])
        good = r["path"] == e["path"] and abs(r["p_non_cephalic"] - e["p_non_cephalic"]) < 1e-5 and r["prediction"] == e["prediction"]
        ok &= good
        print(f"{e['file']}: {r['path']} {r['p_non_cephalic']:.6f} (expected {e['p_non_cephalic']:.6f}) {'OK' if good else 'MISMATCH'}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session-dir", type=Path, help="directory with exactly 10 or 6 numbered sweep .mp4 files")
    ap.add_argument("--npz", type=Path, help="one .npz with arrays sweep_01 .. sweep_NN ([T, H, W] uint8), optional fps")
    ap.add_argument("--output", type=Path, help="where to write the result JSON")
    ap.add_argument("--patient-id", default=None, help="accepted for v0.1 compatibility; not used")
    ap.add_argument("--model-dir", type=Path, default=HERE / "model")
    ap.add_argument("--onnx-providers", nargs="+", default=None,
                    help="onnxruntime execution providers, e.g. CUDAExecutionProvider CPUExecutionProvider (default: CPU)")
    ap.add_argument("--timing", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--check-test-vectors", action="store_true", help="verify the install against the shipped test vectors")
    a = ap.parse_args()
    if a.check_test_vectors:
        sys.exit(0 if check_test_vectors(a.model_dir) else 1)
    if (a.session_dir is None) == (a.npz is None) or a.output is None:
        ap.error("give --output and exactly one of --session-dir / --npz (or use --check-test-vectors)")
    t_start, t_dec = time.perf_counter(), [0.0]
    if a.npz is not None:
        d = np.load(a.npz)
        keys, reason = npz_sweeps(d.files)
        if reason:
            result = not_available(reason)
        else:
            fps = d["fps"].tolist() if "fps" in d.files else None
            if isinstance(fps, list) and len(fps) == 1:   # a 1-element array = one number for all sweeps
                fps = fps[0]
            fps = fps if isinstance(fps, list) else [fps] * len(keys)
            if len(fps) != len(keys):   # zip would silently drop sweeps (10 sweeps scored as 6), so reject
                result = not_available(f"got {len(fps)} fps values for {len(keys)} sweeps")
            else:
                result = FetalPosition(a.model_dir, a.onnx_providers, a.batch_size).predict_stream(
                    ((d[k], f) for k, f in zip(keys, fps)), a.timing)
    elif not a.session_dir.is_dir():
        result = not_available(f"session-dir does not exist: {a.session_dir}")
    else:
        paths, reason = discover_sweeps(a.session_dir)
        if reason:
            result = not_available(reason)
        else:
            def stream():   # decode one sweep only when the model asks for it; it is released after encoding
                for p in paths:
                    t0 = time.perf_counter()
                    frames, fps = decode_gray(p)
                    t_dec[0] += time.perf_counter() - t0
                    yield frames, fps
            try:
                result = FetalPosition(a.model_dir, a.onnx_providers, a.batch_size).predict_stream(stream(), a.timing)
            except RuntimeError as e:
                result = not_available(str(e))
            if "per_sweep_frame_counts" in result:   # v0.2 named the counts by file stem
                result["per_sweep_frame_counts"] = {p.stem: n for p, n in zip(paths, result["per_sweep_frame_counts"].values())}
    if a.timing and "timing_seconds" in result:   # v0.2's timing fields: decoding separate, total end to end
        ts = result["timing_seconds"]
        result["timing_seconds"] = {"model_load": ts["model_load"], "video_decode": round(t_dec[0], 2),
                                    "mobilefetalclip_inference": ts["mobilefetalclip_inference"],
                                    "feature_and_classify": ts["feature_and_classify"],
                                    "total": round(time.perf_counter() - t_start, 2)}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
