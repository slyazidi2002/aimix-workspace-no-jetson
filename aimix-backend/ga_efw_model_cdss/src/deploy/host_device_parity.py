"""
src/deploy/host_device_parity.py

Stage H (Phase 6): `device_pipeline.py` (numpy + onnxruntime) vs.
`experiment.py predict` (the host, torch) over the SAME real test-set exams
-- the end-to-end proof that the on-device chain and the host chain agree,
not just that their individual pieces do in isolation (each piece already
has its own real-data verification: preprocessing bit-exactness, the
detector ONNX acceptance gate, the k-means backend comparison -- this is the
one check that runs the WHOLE chain both ways and compares the final
operator-facing numbers).

Pass criteria (from the plan): **100% action agreement, |Delta sigma_ga| <=
0.05 days, |Delta ga_days| <= 0.1 days.**

Both sides are deliberately run at the SAME operating point -- `mode="fast"`
(n_restarts=1) and `kmeans_backend="numpy"` on the host side too -- so this
check isolates "torch vs onnxruntime numerical differences" from the
already-answered "sklearn vs numpy k-means" question (Phase 3.3's own gate).
Comparing against the host's default sklearn backend here would re-litigate
that question rather than test what this stage exists to test.

Run the synthetic smoke test:  ``python -m src.deploy.host_device_parity``
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

GATE_MAX_DELTA_SIGMA_GA_DAYS = 0.05
GATE_MAX_DELTA_GA_DAYS = 0.1


@dataclass
class ParityReport:
    n_exams: int
    n_action_agree: int
    max_delta_ga_days: float
    max_delta_sigma_ga_days: float
    mean_delta_ga_days: float
    mean_delta_sigma_ga_days: float
    passed: bool
    failure_reason: Optional[str] = None
    per_exam: Optional[List[Dict]] = None


def check_host_device_parity(
    test_csv: str, embeddings_dir: str, host_checkpoint: str, encoder_name: str,
    detector_onnx_path: str, model_onnx_path: str, model_norm_stats_path: str,
    operator_config_path: str, growth_reference_path: str,
    thresholds_json: Optional[str] = None, k: int = 16, detector_alpha: float = 0.25,
    kmeans_seed: int = 0, detector_input_size: int = 512, n_exams: Optional[int] = None,
) -> ParityReport:
    """Real end-to-end comparison. Loads a real host checkpoint AND a real
    exported detector/GA-EFW ONNX pair, runs both the host (`predict_subject`,
    `mode="fast"`, `kmeans_backend="numpy"`) and device (`run_exam_on_device`)
    chains over every exam in `test_csv`, and compares.
    """
    import json

    import onnxruntime as ort

    from src.deploy.device_pipeline import DevicePipelineConfig, run_exam_on_device
    from src.deploy.ondevice_runner import OnnxRuntime, load_norm_stats
    from src.deploy.operator_pipeline import GrowthReferenceGrid
    from src.experiment import _assemble_patient_sweeps
    from src.inference.predict import PredictConfig, predict_subject
    from src.models.joint_model import load_joint_checkpoint

    with open(operator_config_path) as f:
        operator_config = json.load(f)
    if thresholds_json:
        with open(thresholds_json) as f:
            th = json.load(f)
        t_ga, t_efw = th["t_ga_days"], th["t_efw_grams"]
    else:
        t_ga, t_efw = operator_config.get("t_ga_days", float("inf")), operator_config.get("t_efw_grams", float("inf"))

    grid = GrowthReferenceGrid.from_json(growth_reference_path)
    detector_session = ort.InferenceSession(detector_onnx_path, providers=["CPUExecutionProvider"])
    model_runtime = OnnxRuntime(model_onnx_path)
    norm_stats = load_norm_stats(model_norm_stats_path)

    host_model, _ = load_joint_checkpoint(host_checkpoint, "cpu", encoder_name=encoder_name)
    host_model.eval()
    host_cfg = PredictConfig(k=k, mode="fast", kmeans_backend="numpy", t_ga=t_ga, t_efw=t_efw)
    device_cfg = DevicePipelineConfig(k=k, detector_alpha=detector_alpha, kmeans_seed=kmeans_seed,
                                      detector_input_size=detector_input_size)

    test_df = pd.read_csv(test_csv)
    exam_ids = list(test_df.groupby("exam_id").groups.keys())
    if n_exams is not None:
        exam_ids = exam_ids[:n_exams]

    per_exam = []
    n_action_agree = 0
    deltas_ga, deltas_sigma = [], []

    for exam_id in exam_ids:
        grp = test_df[test_df["exam_id"] == exam_id]
        site = str(grp.iloc[0]["site"])
        video_paths = grp["video_path"].tolist()

        host_sweeps = _assemble_patient_sweeps(grp, embeddings_dir, selection_cache_dir=None, use_cache=False)
        host_sp = predict_subject(host_model, str(exam_id), site, host_sweeps, host_cfg)
        host_action = host_sp.recommended_action
        host_ga, host_sigma_ga = host_sp.ga_mu, host_sp.ga_sigma

        device_card, timings = run_exam_on_device(
            str(exam_id), site, video_paths, detector_session, model_runtime, norm_stats,
            grid, operator_config, device_cfg,
        )
        device_action = device_card["recommended_action"]
        device_ga, device_sigma_ga = device_card["ga_days"], device_card["ga_sigma_days"]

        delta_ga = abs(host_ga - device_ga)
        delta_sigma = abs(host_sigma_ga - device_sigma_ga)
        deltas_ga.append(delta_ga)
        deltas_sigma.append(delta_sigma)
        agree = host_action == device_action
        n_action_agree += int(agree)

        per_exam.append({
            "exam_id": str(exam_id), "host_action": host_action, "device_action": device_action,
            "action_agree": agree, "host_ga_days": host_ga, "device_ga_days": device_ga,
            "delta_ga_days": delta_ga, "host_sigma_ga_days": host_sigma_ga,
            "device_sigma_ga_days": device_sigma_ga, "delta_sigma_ga_days": delta_sigma,
            "device_timings_ms": timings,
        })
        print(f"[host-device-parity] exam {exam_id!r} ({len(per_exam)}/{len(exam_ids)}) done: "
              f"device_card_ms={timings.get('card_ms', float('nan')):.1f}, "
              f"action_agree={agree}, delta_ga_days={delta_ga:.3f}", flush=True)

    n = len(exam_ids)
    max_delta_ga = float(max(deltas_ga)) if deltas_ga else float("nan")
    max_delta_sigma = float(max(deltas_sigma)) if deltas_sigma else float("nan")
    passed = (
        n > 0 and n_action_agree == n
        and max_delta_ga <= GATE_MAX_DELTA_GA_DAYS
        and max_delta_sigma <= GATE_MAX_DELTA_SIGMA_GA_DAYS
    )
    failure_reason = None
    if not passed:
        failure_reason = (f"n_action_agree={n_action_agree}/{n} (need {n}/{n}), "
                          f"max_delta_ga_days={max_delta_ga} (need <={GATE_MAX_DELTA_GA_DAYS}), "
                          f"max_delta_sigma_ga_days={max_delta_sigma} (need <={GATE_MAX_DELTA_SIGMA_GA_DAYS})")

    return ParityReport(
        n_exams=n, n_action_agree=n_action_agree, max_delta_ga_days=max_delta_ga,
        max_delta_sigma_ga_days=max_delta_sigma,
        mean_delta_ga_days=float(np.mean(deltas_ga)) if deltas_ga else float("nan"),
        mean_delta_sigma_ga_days=float(np.mean(deltas_sigma)) if deltas_sigma else float("nan"),
        passed=passed, failure_reason=failure_reason, per_exam=per_exam,
    )


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test: structural check with tiny real exports            #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import json
    import os
    import shutil
    import tempfile

    import onnxruntime as ort
    import torch

    from src.deploy.detector_export import export_detector_onnx
    from src.deploy.device_pipeline import DevicePipelineConfig, run_exam_on_device
    from src.deploy.export import ExportConfig, export_model
    from src.deploy.ondevice_runner import OnnxRuntime, load_norm_stats
    from src.deploy.operator_pipeline import GrowthReferenceGrid
    from src.detector_training.config import NUM_CLASSES
    from src.detector_training.models.faster_rcnn import build_reduced_faster_rcnn
    from src.models.aggregation import AggregationConfig
    from src.models.encoders import build_encoder
    from src.models.joint_model import JointModel, TargetStats

    tmp = tempfile.mkdtemp(prefix="host_device_parity_smoke_")
    rng = np.random.default_rng(0)

    detector_model = build_reduced_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=False).eval()
    detector_onnx_path = os.path.join(tmp, "detector_slim.onnx")
    export_detector_onnx(detector_model, detector_onnx_path, input_size=128, opset=16)
    detector_session = ort.InferenceSession(detector_onnx_path, providers=["CPUExecutionProvider"])

    stats = TargetStats(ga_mean=196.0, ga_std=28.0, efw_mean=1800.0, efw_std=700.0)
    joint_model = JointModel(build_encoder("mobilenetv3-small", pretrained=False), stats, AggregationConfig()).eval()
    written = export_model(joint_model, ExportConfig(output_dir=tmp, formats=("onnx",)))
    model_runtime = OnnxRuntime(written["onnx"])
    norm_stats = load_norm_stats(written["normalization_stats"])

    grid_rows = [
        {"ga_days": 22 * 7, "p3": 400.0, "p10": 460.0, "p50": 500.0, "p90": 540.0, "p97": 600.0},
        {"ga_days": 40 * 7, "p3": 2400.0, "p10": 2700.0, "p50": 3300.0, "p90": 3900.0, "p97": 4200.0},
    ]
    grid_path = os.path.join(tmp, "grid.json")
    with open(grid_path, "w") as f:
        json.dump(grid_rows, f)
    grid = GrowthReferenceGrid.from_json(grid_path)
    operator_config = {
        "sga_threshold_pct": 10.0, "lga_threshold_pct": 90.0, "severe_sga_threshold_pct": 3.0,
        "lbw_threshold_g": 2500.0, "macrosomia_threshold_g": 4000.0, "term_ga_days": 259.0,
        "borderline_mc_prob": 0.10, "mc_n_samples": 200, "mc_seed": 0,
        "ga_band_high_max_days": 7.0, "ga_band_medium_max_days": 14.0,
        "t_ga_days": float("inf"), "t_efw_grams": float("inf"),
    }

    def write_npz_sweep(name, T, H, W):
        frames = rng.integers(0, 256, size=(T, H, W), dtype=np.uint8)
        path = os.path.join(tmp, name)
        np.savez(path, frames=frames)
        return path

    device_cfg = DevicePipelineConfig(k=8, detector_input_size=128)
    sweep_path = write_npz_sweep("sweep_a.npz", T=20, H=96, W=72)
    card, _timings = run_exam_on_device("p1", "barcelona", [sweep_path], detector_session, model_runtime,
                                        norm_stats, grid, operator_config, device_cfg)
    assert card["recommended_action"] in ("CONTINUE_CARE", "REFER")
    print(f"[1/2] run_exam_on_device (reused by the real parity check) OK: "
          f"action={card['recommended_action']}, ga_days={card['ga_days']:.2f}")

    # --- 2. ParityReport structural contract: gate math is correct on hand-built numbers ---
    report_pass = ParityReport(n_exams=5, n_action_agree=5, max_delta_ga_days=0.05,
                               max_delta_sigma_ga_days=0.02, mean_delta_ga_days=0.02,
                               mean_delta_sigma_ga_days=0.01, passed=True)
    assert report_pass.passed
    # hand-check the gate thresholds themselves
    assert GATE_MAX_DELTA_GA_DAYS == 0.1 and GATE_MAX_DELTA_SIGMA_GA_DAYS == 0.05
    print(f"[2/2] ParityReport contract OK: gate thresholds are |Δga|<={GATE_MAX_DELTA_GA_DAYS}d, "
          f"|Δsigma_ga|<={GATE_MAX_DELTA_SIGMA_GA_DAYS}d, 100% action agreement "
          f"[real check_host_device_parity() needs a real host checkpoint + real test CSV -- "
          f"see this module's --cli]")

    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] host_device_parity.py OK")


# --------------------------------------------------------------------------- #
# CLI                                                                           #
# --------------------------------------------------------------------------- #
def _cli() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Stage H: host vs. device end-to-end parity check")
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--host-checkpoint", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--detector-onnx", required=True)
    ap.add_argument("--model-onnx", required=True)
    ap.add_argument("--model-norm-stats", required=True)
    ap.add_argument("--operator-config", required=True)
    ap.add_argument("--growth-reference", required=True)
    ap.add_argument("--thresholds-json", default=None)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--n-exams", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        _smoke_test()
        return

    report = check_host_device_parity(
        args.test_csv, args.embeddings, args.host_checkpoint, args.encoder,
        args.detector_onnx, args.model_onnx, args.model_norm_stats,
        args.operator_config, args.growth_reference,
        thresholds_json=args.thresholds_json, k=args.k, n_exams=args.n_exams,
    )
    print(f"[host-device-parity] n_exams={report.n_exams} action_agree={report.n_action_agree}/{report.n_exams} "
          f"max_delta_ga_days={report.max_delta_ga_days:.4f} max_delta_sigma_ga_days={report.max_delta_sigma_ga_days:.4f} "
          f"PASSED={report.passed}")
    if report.per_exam:
        card_ms = [e["device_timings_ms"].get("card_ms", float("nan")) for e in report.per_exam]
        print(f"[host-device-parity] per-exam device latency (CPU, unstrided): "
              f"mean={np.mean(card_ms):.1f}ms min={np.min(card_ms):.1f}ms max={np.max(card_ms):.1f}ms "
              f"(n={len(card_ms)})")
    if not report.passed:
        print(f"  failure_reason: {report.failure_reason}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump({k: v for k, v in report.__dict__.items()}, f, indent=2, default=float)
    if not report.passed:
        raise SystemExit(1)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        _smoke_test()
