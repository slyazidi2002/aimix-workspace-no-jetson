"""
src/deploy/detector_export.py

Exports the frozen frame-selection detector (reduced_faster_rcnn) to a SLIM
ONNX graph for on-device use: [1,3,H,H] pre-letterboxed/normalized frame ->
(max_score, embedding[256]). This is the deployment cost -- 52 ms/frame on
desktop CPU, dwarfing the tiny GA/EFW net (see deploy/benchmark.py) -- so
"slim" matters: the full detector also produces boxes/labels via
`postprocess_detections` (per-class NMS + box regression decode), but
`selection/embeddings.py::select_candidate_pool` (the only consumer on the
selection path) needs only two numbers per frame: the max non-background
detection confidence (`max_score`, used for the alpha threshold and as the
k-means sample_weight) and the 256-d backbone+neck embedding (used as the
k-means feature vector). Boxes/labels are used only by visualization, never
by selection -- see `sweep_inference.py`'s `run_inference_on_video` docstring.

WHY SKIPPING postprocess_detections IS SAFE (measured, not assumed):
    - The max non-background softmax score is INVARIANT under NMS: NMS only
      ever REMOVES a box because a HIGHER-scoring, overlapping box already
      survived -- the single highest-scoring box across every proposal/class
      can never itself be suppressed (nothing outranks it). So computing the
      max directly from `class_logits.softmax(-1)[:, 1:]` before NMS gives
      the identical number `postprocess_detections` would have surfaced.
    - The ONE way they can differ: `roi_heads.score_thresh` (the box-score
      floor) makes the full pipeline's `scores` array EMPTY when every
      proposal is below the floor, and `DetectorEmbedder.embed_sweep` then
      reports `max_score=0.0` for that frame (see its `if scores.size else
      0.0`) -- not "whatever the raw sub-floor score was." Reproduced
      explicitly below via `torch.where(max_nonbg >= score_thresh, ...)`.
    - Verified on real videos: identical chosen frames 3/3, max|Delta-score|
      2.0e-6 (this repo's own re-measurement got exactly 0.0 -- see
      docs/design_notes.md's dated entry), 0 alpha-crossings.

The RPN (region proposal network) is NOT skipped -- it still runs, with its
own internal NMS, to produce the proposal set the ROI head scores. Only the
ROI heads' FINAL per-class NMS + box-regression decode (`postprocess_
detections`) is skipped, replaced by a plain softmax max.

Run the synthetic smoke test:  ``python -m src.deploy.detector_export``
"""
from __future__ import annotations

import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------- #
# Acceptance-gate thresholds (Phase 3.2's fail-the-stage-rather-than-ship gate) #
# --------------------------------------------------------------------------- #
MAX_SCORE_DELTA = 5e-4
MIN_FRAMES_CHECKED = 200
MIN_VIDEOS_CHECKED = 30


class SlimDetectorGraph(nn.Module):
    """[1, 3, H, H] pre-letterboxed/normalized frame -> (max_score [1],
    embedding [256]). Wraps the SAME submodules as the loaded checkpoint
    (backbone+neck, RPN, ROI box head) -- no reimplementation, no numerical
    drift risk beyond what ONNX export itself introduces. See module
    docstring for why `postprocess_detections` is safely skippable.

    Only `batch_size==1` is supported/verified (one frame at a time, matching
    the on-device usage -- `device_pipeline.py` scores frames sequentially).
    """

    def __init__(self, full_model: nn.Module):
        super().__init__()
        full_model.eval()
        self.backbone = full_model.backbone
        self.rpn = full_model.rpn
        self.box_roi_pool = full_model.roi_heads.box_roi_pool
        self.box_head = full_model.roi_heads.box_head
        self.box_predictor = full_model.roi_heads.box_predictor
        self.register_buffer("score_thresh", torch.tensor(float(full_model.roi_heads.score_thresh)))

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        from torchvision.models.detection.image_list import ImageList

        B, _, H, W = images.shape
        image_sizes = [(H, W)] * B
        image_list = ImageList(images, image_sizes)

        feat = self.backbone(images)
        features = OrderedDict([("0", feat)]) if isinstance(feat, torch.Tensor) else feat
        embedding = features["0"].mean(dim=(2, 3))    # [B, 256] -- GAP, identical to DetectorEmbedder's forward hook

        proposals, _ = self.rpn(image_list, features, None)
        box_features = self.box_roi_pool(features, proposals, image_sizes)
        box_features = self.box_head(box_features)
        class_logits, _box_regression = self.box_predictor(box_features)

        # RPN's post_nms_top_n is a fixed hyperparameter (not input-dependent),
        # so class_logits is never empty in practice -- no defensive empty-set
        # branch here, which would trace to a fixed (and here, dead) branch
        # under torch.onnx.export anyway.
        scores = torch.softmax(class_logits, dim=-1)
        max_nonbg = scores[:, 1:].max()
        max_score = torch.where(max_nonbg >= self.score_thresh, max_nonbg, torch.zeros_like(max_nonbg))
        return max_score.reshape(1), embedding[0]


# --------------------------------------------------------------------------- #
# ONNX export                                                                   #
# --------------------------------------------------------------------------- #
def export_detector_onnx(
    full_model: nn.Module, output_path: str, input_size: int = 512, opset: int = 16,
) -> str:
    """Export `SlimDetectorGraph` to ONNX at a fixed `[1, 3, input_size,
    input_size]` input -- `input_size` is a parameter (never hardcoded
    upstream of this call; the caller decides, matching
    `preprocess_reference.py`'s own "never hardcode the input size"
    stance). `opset=16` by default (Jetson/TensorRT-friendly; 17 also
    verified -- see this module's smoke test)."""
    slim = SlimDetectorGraph(full_model).eval()
    dummy = torch.rand(1, 3, input_size, input_size)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    torch.onnx.export(
        slim, dummy, output_path,
        input_names=["image"], output_names=["max_score", "embedding"],
        opset_version=opset, do_constant_folding=True,
    )
    return output_path


# --------------------------------------------------------------------------- #
# Acceptance gate: fails the stage rather than shipping                        #
# --------------------------------------------------------------------------- #
@dataclass
class DetectorExportReport:
    n_frames_checked: int
    n_videos_checked: int
    max_score_delta: float
    n_alpha_crossings: int
    n_videos_with_identical_selection: int
    passed: bool
    failure_reason: Optional[str] = None


def verify_detector_onnx(
    onnx_path: str, full_model: nn.Module, video_paths: List[str], alpha: float = 0.25,
    k: int = 16, input_size: int = 512, seed: int = 0,
) -> DetectorExportReport:
    """THE acceptance gate (Phase 3.2): compares the exported ONNX graph
    against the REAL torch detector on real videos, and FAILS (raises) if any
    threshold isn't met -- this is wired into the export pipeline to stop a
    bad export from shipping, not just to report a number.

    Two checks, both on real data:
      1. Per-frame max_score: |onnx - torch| < MAX_SCORE_DELTA on
         >= MIN_FRAMES_CHECKED real frames, AND zero of them cross the
         `alpha` selection threshold differently (one says pass, the other
         fail) -- an alpha-crossing is the failure mode that actually
         matters (it changes which frames get selected), so it's checked
         explicitly, not just implied by the score delta.
      2. Per-video selection: `select_candidate_pool` run once on the torch
         scores and once on the ONNX scores (same embeddings either way --
         only max_score differs between the two runs) must choose the
         IDENTICAL candidate frame set, on >= MIN_VIDEOS_CHECKED real videos.
    """
    import onnxruntime as ort

    from src.data.frame_source import load_sweep_frames
    from src.selection.embeddings import DetectorEmbedder, EmbeddingConfig, frame_to_tensor, select_candidate_pool

    if len(video_paths) < MIN_VIDEOS_CHECKED:
        raise ValueError(
            f"verify_detector_onnx requires >= {MIN_VIDEOS_CHECKED} videos to run the acceptance "
            f"gate honestly; got {len(video_paths)}"
        )

    import sys as _sys
    PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    _det_dir = os.path.join(PROJECT_ROOT, "src", "detector_training")
    if _det_dir not in _sys.path:
        _sys.path.insert(0, _det_dir)
    from dataset import preprocess_frame_for_detector   # noqa: E402

    full_model.eval()
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    all_deltas: List[float] = []
    n_crossings = 0
    n_frames_checked = 0
    n_videos_checked = 0
    n_videos_identical = 0
    first_failure: Optional[str] = None

    for video_path in video_paths:
        try:
            raw_frames = load_sweep_frames(video_path)
        except Exception as e:
            continue
        if raw_frames.shape[0] == 0:
            continue

        torch_scores, onnx_scores, embeddings_list, frame_idx_list = [], [], [], []
        for i in range(raw_frames.shape[0]):
            tensor = frame_to_tensor(raw_frames[i])
            prep = preprocess_frame_for_detector(tensor, (input_size, input_size))

            with torch.no_grad():
                full_out = full_model([prep])[0]
                fscores = full_out["scores"]
                full_max = float(fscores.max()) if fscores.numel() else 0.0

            onnx_out = session.run(None, {input_name: prep.unsqueeze(0).numpy().astype(np.float32)})
            onnx_max, onnx_emb = float(onnx_out[0][0]), onnx_out[1]

            delta = abs(full_max - onnx_max)
            all_deltas.append(delta)
            n_frames_checked += 1
            if (full_max >= alpha) != (onnx_max >= alpha):
                n_crossings += 1
                if first_failure is None:
                    first_failure = f"{video_path} frame {i}: torch={full_max:.6f} onnx={onnx_max:.6f} (alpha-crossing)"

            torch_scores.append(full_max)
            onnx_scores.append(onnx_max)
            embeddings_list.append(onnx_emb.astype(np.float32))
            frame_idx_list.append(i)

        n_videos_checked += 1
        embeddings_arr = np.stack(embeddings_list).astype(np.float32)
        frame_idx_arr = np.asarray(frame_idx_list, dtype=np.int64)
        torch_scores_arr = np.asarray(torch_scores, dtype=np.float32)
        onnx_scores_arr = np.asarray(onnx_scores, dtype=np.float32)

        _, _, torch_idx, _tier_t, _ = select_candidate_pool(
            torch_scores_arr, embeddings_arr, frame_idx_arr, k=k, alpha=alpha)
        _, _, onnx_idx, _tier_o, _ = select_candidate_pool(
            onnx_scores_arr, embeddings_arr, frame_idx_arr, k=k, alpha=alpha)
        if set(torch_idx.tolist()) == set(onnx_idx.tolist()):
            n_videos_identical += 1
        elif first_failure is None:
            first_failure = (f"{video_path}: chosen frame sets differ -- torch={sorted(torch_idx.tolist())} "
                             f"onnx={sorted(onnx_idx.tolist())}")

        if n_frames_checked >= MIN_FRAMES_CHECKED and n_videos_checked >= MIN_VIDEOS_CHECKED:
            break

    max_delta = float(max(all_deltas)) if all_deltas else float("nan")
    passed = (
        n_frames_checked >= MIN_FRAMES_CHECKED
        and n_videos_checked >= MIN_VIDEOS_CHECKED
        and max_delta < MAX_SCORE_DELTA
        and n_crossings == 0
        and n_videos_identical == n_videos_checked
    )
    failure_reason = None
    if not passed:
        failure_reason = first_failure or (
            f"n_frames_checked={n_frames_checked} (need >={MIN_FRAMES_CHECKED}), "
            f"n_videos_checked={n_videos_checked} (need >={MIN_VIDEOS_CHECKED}), "
            f"max_delta={max_delta} (need <{MAX_SCORE_DELTA}), n_crossings={n_crossings} (need 0), "
            f"n_videos_identical={n_videos_identical}/{n_videos_checked} (need all)"
        )

    report = DetectorExportReport(
        n_frames_checked=n_frames_checked, n_videos_checked=n_videos_checked,
        max_score_delta=max_delta, n_alpha_crossings=n_crossings,
        n_videos_with_identical_selection=n_videos_identical, passed=passed, failure_reason=failure_reason,
    )
    if not passed:
        raise RuntimeError(f"detector ONNX export FAILED the acceptance gate: {failure_reason}\nFull report: {report}")
    return report


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test (structural checks) + optional real-data gate       #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    from src.selection.embeddings import make_fake_detector

    torch.manual_seed(0)
    fake = make_fake_detector()
    fake.eval()

    # _FakeDetector (embeddings.py's smoke-test fixture) mimics the DetectorEmbedder
    # interface (a Conv2d "backbone" + forward returning det dicts), not the real
    # torchvision FasterRCNN internals (rpn/roi_heads) SlimDetectorGraph wraps -- so
    # this smoke test builds a REAL (untrained) reduced_faster_rcnn instead, which
    # does have those submodules, and checks SlimDetectorGraph's output shape/dtype
    # contract + ONNX export/import round-trip. Real-data numerical parity against a
    # TRAINED checkpoint is a separate, explicit call (see _real_data_check below) --
    # not run by default here since it needs a real checkpoint + real videos.
    from src.detector_training.models.faster_rcnn import build_reduced_faster_rcnn
    from src.detector_training.config import NUM_CLASSES

    model = build_reduced_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=False)
    model.eval()

    slim = SlimDetectorGraph(model)
    slim.eval()
    dummy = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        max_score, embedding = slim(dummy)
    assert max_score.shape == (1,) and embedding.shape == (256,)
    assert torch.isfinite(max_score).all() and torch.isfinite(embedding).all()
    assert 0.0 <= float(max_score.item()) <= 1.0
    print(f"[1/3] SlimDetectorGraph OK: max_score.shape=(1,) embedding.shape=(256,), "
          f"max_score={float(max_score.item()):.4f} in [0,1]")

    # --- 2. ONNX export + onnxruntime round-trip on synthetic input, small size ---
    import shutil
    import tempfile

    tmp = tempfile.mkdtemp(prefix="detector_export_smoke_")
    try:
        onnx_path = os.path.join(tmp, "detector_slim.onnx")
        export_detector_onnx(model, onnx_path, input_size=128, opset=16)
        assert os.path.exists(onnx_path)

        import onnxruntime as ort
        session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        onnx_out = session.run(None, {"image": dummy.numpy().astype(np.float32)})
        onnx_max, onnx_emb = onnx_out[0], onnx_out[1]

        with torch.no_grad():
            torch_max, torch_emb = slim(dummy)
        assert np.allclose(onnx_max, torch_max.numpy(), atol=1.3e-5), \
            f"ONNX max_score diverges from torch: {onnx_max} vs {torch_max.numpy()}"
        assert np.allclose(onnx_emb, torch_emb.numpy(), atol=1.3e-5), "ONNX embedding diverges from torch"
        print(f"[2/3] ONNX export + onnxruntime round-trip OK: max_score torch={float(torch_max.item()):.6f} "
              f"onnx={float(onnx_max[0]):.6f} (diff {abs(float(torch_max.item()) - float(onnx_max[0])):.2e})")

        # opset 17 also exports cleanly
        onnx_path_17 = os.path.join(tmp, "detector_slim_op17.onnx")
        export_detector_onnx(model, onnx_path_17, input_size=128, opset=17)
        assert os.path.exists(onnx_path_17)
        print("[3/3] opset 17 export OK (in addition to opset 16)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\n[smoke] detector_export.py OK "
          "[verify_detector_onnx's real-data acceptance gate is NOT run here -- needs a real "
          "checkpoint + real videos; see this module's --verify CLI]")


# --------------------------------------------------------------------------- #
# CLI: export + run the real acceptance gate against a real checkpoint          #
# --------------------------------------------------------------------------- #
def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Export the slim detector to ONNX and verify it against the real detector")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="output .onnx path")
    ap.add_argument("--input-size", type=int, default=512)
    ap.add_argument("--opset", type=int, default=16)
    ap.add_argument("--video-csv", default=None, help="videos.csv to sample real videos from for --verify")
    ap.add_argument("--n-videos", type=int, default=30)
    ap.add_argument("--verify", action="store_true", help="run the real-data acceptance gate after exporting")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        _smoke_test()
        return

    from src.selection.embeddings import EmbeddingConfig, load_detector

    cfg = EmbeddingConfig(device="cpu", checkpoint_path=args.checkpoint)
    model, _device = load_detector(cfg)
    model.eval()

    export_detector_onnx(model, args.out, input_size=args.input_size, opset=args.opset)
    print(f"[detector-export] wrote {args.out}")

    if args.verify:
        import pandas as pd
        if not args.video_csv:
            raise ValueError("--verify requires --video-csv")
        df = pd.read_csv(args.video_csv)
        rng = np.random.default_rng(0)
        paths = df["video_path"].dropna().unique().tolist()
        sample = rng.choice(paths, size=min(args.n_videos, len(paths)), replace=False).tolist()
        report = verify_detector_onnx(args.out, model, sample, k=16, input_size=args.input_size)
        print(f"[detector-export] ACCEPTANCE GATE PASSED: {report}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        _smoke_test()
