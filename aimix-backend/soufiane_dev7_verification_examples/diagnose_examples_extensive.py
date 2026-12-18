"""Runs the QC team's 14 verification videos and reports every difference instead of stopping at the first.

    cd /app && PYTHONPATH=GenAIMIX_dev7_r2_Soufiane/baseline:GenAIMIX_dev7_r2_Soufiane/src \
        python3 diagnose_examples.py soufiane_dev7_verification_examples

Prints the library versions (OpenCV and its FFmpeg decide the decoded pixels), then for each video whether the
objective flags (the ones the nurse sees) match, and when they do not, expected vs. actual in short form.
Experimental cards are compared too but only counted (AIMIX does not show them).
"""
import json
import platform
import re
import sys
from pathlib import Path

import cv2
import numpy as np

import genaimix_qc_dev5
from genaimix_qc_dev5 import analyze


def short(flags):
    """Objective flags -> [code, measured value, intervals in s] (rounded) for a readable comparison."""
    out = []
    for f in flags:
        iv = [(round(i["start_s"], 3), round(i["end_s_exclusive"], 3), i.get("start_frame"), i.get("end_frame_inclusive"))
              for i in (f.get("intervals") or [])]
        out.append({"code": f.get("reason_code"), "value": f.get("measured_value"), "intervals": iv})
    return out


def first_difference(a, b, path="flags"):
    """Path of the first field that differs between two JSON values."""
    if type(a) is not type(b):
        return f"{path}: {a!r} != {b!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'expected' if k in a else 'actual'}"
            d = first_difference(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} items expected, {len(b)} actual"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: expected {a!r}, actual {b!r}"


def main(folder):
    root = Path(folder)
    build = cv2.getBuildInformation()
    ffmpeg = re.findall(r"(avcodec|avformat|avutil|swscale):\s+YES \(([^)]+)\)", build)
    print("python", platform.python_version(), platform.machine(), "| numpy", np.__version__, "| opencv", cv2.__version__)
    print("opencv FFmpeg:", ", ".join(f"{k} {v}" for k, v in ffmpeg) or "not found in build info")
    print("QC code:", Path(genaimix_qc_dev5.__file__).parent, "\n")

    records = json.loads((root / "expected_outputs.json").read_text())
    same = 0
    for entry in records:
        path = root / entry["file"]
        exp = entry["expected"]
        res = analyze(path)
        status = res["baseline"]["status"]
        flags_ok = res["objective_recording_flags"] == exp["objective_recording_flags"]
        cards_ok = res["experimental_preview"]["cards"] == exp["cards"]
        same += flags_ok
        print(f"{'SAME' if flags_ok else 'DIFF'}  {entry['file']:26s} status {status}   flags {'same' if flags_ok else 'DIFFERENT'}"
              f"   experimental cards {'same' if cards_ok else 'different'}")
        if not flags_ok:
            e, a = short(exp["objective_recording_flags"]), short(res["objective_recording_flags"])
            print("      expected:", e)
            print("      actual:  ", a)
            if e == a:
                print("      (codes/intervals equal; first differing field:",
                      first_difference(exp["objective_recording_flags"], res["objective_recording_flags"]), ")")
    print(f"\nObjective flags identical on {same} of {len(records)} files.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "soufiane_dev7_verification_examples")
