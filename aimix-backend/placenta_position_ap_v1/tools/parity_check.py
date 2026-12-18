#!/usr/bin/env python3
"""Compare the ORIGINAL torch placenta A/P pipeline with the torch-free one on the same sweeps.
Needs torch + torchvision (development machine only).

    python3 parity_check.py --selector-onnx ../selector_official_holdout_v1.onnx \\
        --patient /path/to/temp_sessions/P123_2026-10-19 [--patient ...]

A patient folder holds sweep_01.mp4, sweep_02.mp4, ... (acquisition order = file order).
Pass:  same selected frames in every sweep, |posterior difference| < 1e-4, same predicted class.
"""
import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))            # position_model.py, *_torch.py
sys.path.insert(0, str(HERE.parent))     # torch-free selector_core.py, position_core.py


def decode_gray(mp4):
    """Same decode as main.py load_video_frames: OpenCV, BGR -> gray, uint8 [T,H,W]."""
    cap = cv2.VideoCapture(str(mp4))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    cap.release()
    if not frames:
        raise ValueError(f"no frames decoded from {mp4}")
    return np.stack(frames)


def patient_sweeps(folder):
    names = sorted(f.name for f in Path(folder).iterdir() if re.fullmatch(r"sweep_\d{2}\.mp4", f.name))
    return [decode_gray(Path(folder) / n) for n in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selector-onnx", required=True)
    ap.add_argument("--checkpoint", default=str(HERE / "position_ap_deploy_v1.pt"))
    ap.add_argument("--patient", action="append", required=True, help="folder with sweep_NN.mp4 (repeatable)")
    ap.add_argument("--no-hash-check", action="store_true", help="only for testing with a stand-in selector")
    args = ap.parse_args()

    import selector_core_torch as sel_torch
    import position_core_torch as pos_torch
    import selector_core as sel_new
    import position_core as pos_new

    torch_clf = pos_torch.PlacentaPositionClassifier(
        args.checkpoint, sel_torch.PlacentaFrameSelector(args.selector_onnx, resize_backend="torch"),
        verify_selector_hash=not args.no_hash_check)
    new_clf = pos_new.PlacentaPositionClassifier(
        sel_new.PlacentaFrameSelector(args.selector_onnx, resize_backend="pil"),
        verify_hashes=not args.no_hash_check)

    all_ok = True
    for folder in args.patient:
        sweeps = patient_sweeps(folder) if Path(folder).is_dir() else None
        if not sweeps:
            print(f"{folder}: no sweep_NN.mp4 found"); all_ok = False; continue
        a, b = torch_clf.predict_patient(sweeps), new_clf.predict_patient(sweeps)
        same_frames = [x["selected_frame_indices"] for x in a["selection"]] == [x["selected_frame_indices"] for x in b["selection"]]
        diff = abs(a["posterior_probability"] - b["posterior_probability"])
        ok = same_frames and diff < 1e-4 and a["predicted_class"] == b["predicted_class"]
        all_ok &= ok
        print(f"{'OK  ' if ok else 'FAIL'} {Path(folder).name}: torch={a['posterior_probability']:.6f} ({a['predicted_class']})  "
              f"torch-free={b['posterior_probability']:.6f} ({b['predicted_class']})  |diff|={diff:.1e}  same frames={same_frames}")
        if not same_frames:
            for x, y in zip(a["selection"], b["selection"]):
                if x["selected_frame_indices"] != y["selected_frame_indices"]:
                    print(f"     sweep {x['sweep_input_index']}: torch {x['selected_frame_indices']}  torch-free {y['selected_frame_indices']}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
