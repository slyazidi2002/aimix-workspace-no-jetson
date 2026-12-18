"""Historical Lumify QC metrics and review alerts; run --mock for UI examples.

Input to compute_metrics: decoded grayscale [T,H,W], on the SAME intensity
scale and with the SAME geometry as the original June calibration notebook.
This module deliberately does not choose a DICOM color-decoding pipeline.
"""

import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LOW_CHECKS = {
    "dyn_median": {
        "title": "Low contrast",
        "meaning": "The difference between dark and bright pixel intensities is unusually small. This does not identify too dark versus too bright.",
        "message": "Please check the live image. If it looks too dark, gently increase the gain; if it looks too bright, gently decrease it. Repeat the prescribed sweep if the required view was not captured.",
    },
    "var_p10": {
        "title": "Little image variation",
        "meaning": "Some sampled frames have unusually little variation in pixel intensity. This does not prove the image is blank.",
        "message": "Please check probe contact and the live image. Adjust the probe position if needed. Repeat the prescribed sweep if the required view was not captured.",
    },
    "grad_p10": {
        "title": "Low image detail",
        "meaning": "Neighboring pixels change less than usual in some sampled frames. This does not establish the cause or prove blur.",
        "message": "Please check that the required view is clear. Check probe position and imaging depth. Repeat the prescribed sweep if the view was not captured clearly.",
    },
    "diff_mean": {
        "title": "Little movement detected",
        "meaning": "Consecutive frames change less than usual. A frozen recording or incomplete sweep is possible, but not proven.",
        "message": "Please check that imaging is live and recording is on. If the sweep was incomplete or frozen, repeat it using the usual sweep technique.",
    },
}


def load_thresholds():
    with (ROOT / "wp5_thresholds_lumify_wp5.csv").open(newline="") as handle:
        row = next(csv.DictReader(handle))
    return {key: value if key == "device" else float(value) for key, value in row.items()}


def compute_metrics(frames):
    """Reproduce the original metric mathematics on full grayscale frames.

    No per-frame normalization, ROI cropping, resizing, or brightness adjustment.
    All image statistics except fan_area_frac include background and overlays.
    """
    import numpy as np
    from scipy.ndimage import binary_fill_holes
    from skimage import measure, morphology

    frames = np.asarray(frames)
    if frames.ndim != 3 or min(frames.shape) < 2:
        raise ValueError("Expected at least two grayscale frames, each at least 2x2")
    if not np.issubdtype(frames.dtype, np.number) or not np.isfinite(frames).all():
        raise ValueError("Frames must contain finite numeric pixel values")
    frames = frames.astype(np.float32)
    if not np.isfinite(frames).all():
        raise ValueError("Pixel values cannot be represented as float32")
    t = len(frames)
    idx = np.linspace(0, t - 1, min(20, t), dtype=int)
    sample = frames[idx]

    # Population variance (ddof=0) per frame, then temporal 10th percentile.
    variances = np.array([float(f.var()) for f in sample], dtype=np.float32)

    # Mean horizontal + mean vertical absolute first differences per frame.
    gradients = np.array([
        float(np.abs(f[:, 1:] - f[:, :-1]).mean()
              + np.abs(f[1:, :] - f[:-1, :]).mean())
        for f in sample
    ], dtype=np.float32)

    # Robust intensity span per frame, then temporal median.
    spans = np.array([
        float(np.percentile(f.reshape(-1), 99) - np.percentile(f.reshape(-1), 1))
        for f in sample
    ], dtype=np.float32)

    # Motion uses EVERY consecutive frame pair, not the 20-frame subset.
    pair_differences = np.abs(frames[1:] - frames[:-1]).reshape(t - 1, -1).mean(axis=1)

    # Historical middle-frame connected-component proxy, not an anatomy mask.
    middle = frames[t // 2]
    cutoff = max(float(np.percentile(middle, 5)), 1.0)
    labels_image = measure.label(middle > cutoff)
    labels, counts = np.unique(labels_image, return_counts=True)
    if len(labels) <= 1:
        mask = np.zeros_like(middle, dtype=bool)
    else:
        ordered = labels[np.argsort(counts)[::-1]]
        largest = ordered[1] if ordered[0] == 0 else ordered[0]
        mask = (labels_image == largest).astype(np.uint8)
        mask = binary_fill_holes(morphology.dilation(mask)).astype(bool)

    return {
        "var_p10": float(np.percentile(variances, 10)),
        "grad_p10": float(np.percentile(gradients, 10)),
        "dyn_median": float(np.median(spans)),
        "diff_mean": float(pair_differences.mean()),
        "fan_area_frac": float(mask.mean()),
    }


def evaluate(metrics):
    """Return each check, its explanation, and an overall technical status.

    FAIL is the historical rule label; it requests review, not automatic rescan.
    Missing/invalid metrics produce QC_UNAVAILABLE while preserving known flags.
    """
    thresholds = load_thresholds()
    checks = []
    for name in (*LOW_CHECKS, "fan_area_frac"):
        supplied = metrics.get(name)
        try:
            value = float(supplied)
            valid = not isinstance(supplied, (bool, str)) and math.isfinite(value) and value >= 0
            if name == "fan_area_frac":
                valid = valid and value <= 1
        except (TypeError, ValueError, OverflowError):
            value, valid = None, False
        check = {"metric": name, "value": value if valid else None}
        if not valid:
            check.update(status="QC_UNAVAILABLE", title="Check unavailable",
                         meaning="This metric is missing or invalid.",
                         message="We could not check this recording. Please review it and request technical help if needed.")
        elif name in LOW_CHECKS:
            warn = thresholds[name + "_warn_p5"]
            fail = thresholds[name + "_fail_p1"]
            status = "FAIL" if value < fail else "WARN" if value < warn else "PASS"
            check.update(LOW_CHECKS[name])
            check.update(status=status, warn_below=warn, fail_below=fail)
            if status == "PASS":
                check["message"] = "No issue flagged by this check."
        else:
            low = thresholds["fan_area_fail_low_p1"]
            high = thresholds["fan_area_fail_high_p99"]
            status = "FAIL" if value < low or value > high else "PASS"
            check.update(
                status=status, fail_below=low, fail_above=high,
                title="Image-region check",
                meaning="The detected image region is unusually small or large. Image layout or mask detection can cause this; it is not a brightness measurement.",
                message="Please review the recording. If the ultrasound view looks normal, request technical help; another scan may not fix this."
                if status == "FAIL" else "No issue flagged by this check.",
            )
        checks.append(check)
    statuses = {check["status"] for check in checks}
    overall = next(status for status in ("QC_UNAVAILABLE", "FAIL", "WARN", "PASS") if status in statuses)
    return {
        "qc_version": "philips_lumify_wp5_v1_review_handoff",
        "device": "Philips Lumify", "overall_status": overall,
        "checks": checks,
        "interpretation": "Technical screening only. PASS does not establish diagnostic adequacy. FAIL requests review, not automatic rejection or rescan.",
    }


def mock_cases():
    """Illustrative metric values for UI/logic testing, not simulated patients."""
    base = {"var_p10": 700, "grad_p10": 5, "dyn_median": 150,
            "diff_mean": 2.5, "fan_area_frac": 0.45}
    examples = {"all_pass": dict(base)}
    for name, warn, fail in (
        ("dyn_median", 105, 90), ("var_p10", 500, 450),
        ("grad_p10", 3.3, 2.5), ("diff_mean", 1.5, 1.2),
    ):
        examples[name + "_warn"] = {**base, name: warn}
        examples[name + "_fail"] = {**base, name: fail}
    examples["fan_too_small"] = {**base, "fan_area_frac": 0.30}
    examples["fan_too_large"] = {**base, "fan_area_frac": 0.60}
    examples["missing_metric"] = {**base, "diff_mean": None}
    return {name: {"mock_metrics": metrics, "result": evaluate(metrics)}
            for name, metrics in examples.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--mock", action="store_true")
    group.add_argument("--metrics-json", type=Path, help="JSON object with five computed metrics")
    group.add_argument("--frames-npy", type=Path, help="Full grayscale cine; original calibration scale/geometry")
    args = parser.parse_args()
    if args.mock:
        result = mock_cases()
    elif args.metrics_json:
        result = evaluate(json.loads(args.metrics_json.read_text()))
    else:
        import numpy as np
        result = evaluate(compute_metrics(np.load(args.frames_npy, allow_pickle=False)))
    print(json.dumps(result, indent=2, allow_nan=False))
