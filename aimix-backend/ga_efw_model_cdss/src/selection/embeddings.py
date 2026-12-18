"""
Frozen-detector backbone hook: per-frame 256-d embeddings + detections.

Runs the frozen reduced_faster_rcnn detector (MobileNetV3-Large ``.features``
backbone + a 1x1 channel-reduction neck, 960->256 output channels) over a
sweep's frames. During the detector's normal forward pass a ``forward_hook`` on
``model.backbone`` captures the backbone+neck feature map ``[B, 256, H', W']``
and global-average-pools it to a ``[256]``-d embedding per frame -- reusing the
detector's own computation, no extra forward. A frame whose best detection clears
the confidence threshold (``alpha = 0.25``) contributes its embedding (and a
scalar confidence weight = max detection score) to the downstream
confidence-weighted K-means selection.

Design notes
------------
* The backbone is a plain (non-FPN) ``mobilenet_v3_large.features`` + neck with
  ``out_channels = 256``; the hook therefore fires with a raw ``Tensor``
  ``[B, 256, H', W']``. (The ``OrderedDict("0")`` wrap happens *inside*
  ``GeneralizedRCNN.forward`` -- after the backbone call -- so it never reaches
  the hook. We still handle the dict case defensively.)
* Frames are letterbox-padded (aspect-preserving resize + centered pad) to
  ``detector_input_size`` and MobileNetV3-normalized via
  ``detector_training.dataset.preprocess_frame_for_detector`` before being
  fed to the detector, matching its training-time preprocessing exactly.
  This used to be handled implicitly by the detector's internal
  ``GeneralizedRCNNTransform`` (min==max==512), which resized *and*
  normalized with default ImageNet stats - but the detector's own
  normalization is now disabled (``build_faster_rcnn`` passes
  ``image_mean=0, image_std=1``) so the caller must normalize explicitly, and
  the internal transform's padding was bottom/right-anchored rather than
  centered like the letterbox convention the detector was actually trained
  on. Both gaps are closed here rather than relying on the model's internals.
* Evaluation elsewhere is subject-level; this module is per-sweep and per-frame.
  It emits metadata only (per-frame confidence), never uncertainty arithmetic.

Run the synthetic smoke test:  ``python -m src.selection.embeddings``
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

# --------------------------------------------------------------------------- #
# Conventions (imported from the detector's own config - single source of     #
# truth, so this module can't silently drift out of sync with the checkpoint) #
# --------------------------------------------------------------------------- #
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

from src.detector_training.config import (  # noqa: E402
    LABEL_TO_IDX, IDX_TO_LABEL, NUM_CLASSES, RESULTS_DIR as DETECTOR_RESULTS_ROOT,
)

DETECTOR_MODEL_NAME = "reduced_faster_rcnn"
DETECTOR_CHECKPOINT = os.path.join(DETECTOR_RESULTS_ROOT, DETECTOR_MODEL_NAME, f"best_{DETECTOR_MODEL_NAME}.pth")

# `torch` is imported lazily inside the functions/classes that actually need it
# (load_detector, frame_to_tensor, DetectorEmbedder) rather than at module
# level: `select_candidate_pool` itself is pure numpy, and the numpy-only
# device path (src/deploy/device_pipeline.py) needs to import it without
# pulling in torch/torchvision.
#
# dataset.py imports its sibling config.py with a bare `from config import ...`
# (the same detector_training-directory-on-sys.path convention its own
# train.py uses), so it can only be reached this way - not as a clean
# src.detector_training.dataset package import. Needed for
# preprocess_frame_for_detector, used by DetectorEmbedder below to match the
# detector's training-time preprocessing exactly. Also imported lazily (it
# transitively imports torch via dataset.py) inside DetectorEmbedder._frame_to_tensor.
import sys as _sys  # noqa: E402
_det_dir = os.path.join(PROJECT_ROOT, "src", "detector_training")
if _det_dir not in _sys.path:
    _sys.path.insert(0, _det_dir)


@dataclass
class EmbeddingConfig:
    """Config for detector-backbone embedding extraction (InferenceConfig style)."""

    confidence_threshold: float = 0.25          # alpha: per-box score threshold
    embedding_dim: int = 256                     # reduced_faster_rcnn's post-neck channels (960->256)
    detector_input_size: int = 512               # min==max in build_faster_rcnn
    batch_size: int = 8                          # frames per detector forward
    device: str = "cuda"                         # falls back to cpu if unavailable
    checkpoint_path: str = DETECTOR_CHECKPOINT
    # K from SelectGA -- also the target candidate-pool size `select_candidate_pool`
    # widens toward when a sweep has fewer than k frames passing `confidence_threshold`
    # (see that function's docstring for the 3-tier policy this drives).
    k: int = 16


# --------------------------------------------------------------------------- #
# Per-frame / per-sweep result contracts                                       #
# --------------------------------------------------------------------------- #
@dataclass
class FrameEmbedding:
    """One processed frame. ``embedding`` is ALWAYS populated (the backbone
    forward pass already computed it to get ``max_score`` -- there's no extra
    cost to retaining it regardless of ``passed``, only to throwing it away).
    Retaining it for every frame, not just passing ones, is what lets
    `select_candidate_pool` recover more frames for a low-`passed`-count sweep
    without a second detector pass."""

    frame_idx: int
    boxes: np.ndarray            # [n, 4] xyxy in original-frame coords (>= alpha)
    labels: np.ndarray           # [n] int class ids (>= alpha)
    scores: np.ndarray           # [n] float detection scores (>= alpha)
    passed: bool                 # any detection score >= alpha
    max_score: float             # max score over *all* raw detections in the frame (0.0 if none)
    embedding: np.ndarray        # [256] float32, always present


@dataclass
class SweepEmbeddings:
    """All processed frames plus the FINAL candidate-pool embedding matrix for
    K-means -- see `select_candidate_pool` for how that pool is chosen; it is
    NOT simply "every frame with `passed=True`" once a sweep needs Tier 2/3
    recovery."""

    frames: List[FrameEmbedding]     # every processed frame, in order
    embeddings: np.ndarray           # [M, 256] float32, the CHOSEN candidate pool
    weights: np.ndarray              # [M] float32, per-frame K-means weight (see tier below)
    frame_indices: np.ndarray        # [M] int64, source frame_idx of each embedding
    n_frames: int                    # total frames processed
    n_passed: int                    # count with passed=True (alpha pass count -- NOT necessarily M)
    tier: str = "primary"             # "primary" | "recovered" | "uniform_fallback" -- see select_candidate_pool
    scores: np.ndarray = None        # [M] float32, REAL detector score per pooled candidate -- equals
                                       # `weights` in primary/recovered (both ARE the real score there), but
                                       # differs from it in uniform_fallback where `weights` is forced to 1.0
                                       # for k-means multinomial safety while `scores` keeps the true (possibly
                                       # 0) confidence -- the signal `scan_quality_score` should report on.


TIER_PRIMARY = "primary"
TIER_RECOVERED = "recovered"
TIER_UNIFORM_FALLBACK = "uniform_fallback"


def select_candidate_pool(
    scores: np.ndarray, embeddings: np.ndarray, frame_indices: np.ndarray,
    k: int, alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, np.ndarray]:
    """Decide the K-means candidate pool for one sweep from ITS OWN per-frame
    scores/embeddings (every processed frame, not just ones clearing `alpha`
    -- see `FrameEmbedding`'s docstring for why the embedding is always
    available here at no extra cost).

    ALWAYS returns exactly `n_take = min(k, T)` candidates (all `T` if the
    sweep has fewer frames than `k` to begin with) -- every sweep hands
    `weighted_kmeans.select()` the same fixed-size pool to cluster, so a
    sweep's K-means run is never trivially degenerate (e.g. "1 candidate,
    1 forced cluster") just because real detections were sparse. The three
    tiers differ only in WHERE those `n_take` frames come from and HOW
    they're weighted:

    1. PRIMARY (today's exact behavior, unchanged): if >= `n_take` frames
       score >= `alpha`, the pool is every one of them (could be far more
       than `k` -- the actual reduction to `k` representatives happens
       LATER, in the existing `weighted_kmeans.select()` call, not here).
    2. RECOVERED: fewer than `n_take` frames score >= `alpha`, but at least
       `n_take` frames score > 0 -- the sub-threshold signal ALONE is
       enough to fill the pool, so no padding is needed. Pool = the top
       `n_take` frames by raw score. Weighted by their REAL (possibly low)
       score -- deliberately not forced to uniform, so the relatively-better
       frames within the recovered set still get more say in where
       K-means' centroids land.
    3. UNIFORM_FALLBACK: fewer than `n_take` frames score > 0 at all --
       real detections, however sparse (zero of them, one, or anywhere up
       to `n_take - 1`), can't fill the pool alone. Pool = every frame that
       DOES score > 0 (if any) PLUS enough UNIFORMLY TIME-SPACED frames
       from the remaining (score == 0) frames to reach exactly `n_take`
       total. ALL weights in this tier -- including the sparse real
       detections, not just the padding -- are forced to 1.0. This is
       deliberate, not just simplicity: `weighted_kmeans.py`'s
       `numpy_torch` backend seeds its centroids via
       ``torch.multinomial(probs, k_eff, replacement=False)``, which raises
       if fewer than `k_eff` categories have strictly positive probability.
       Since `k_eff` can equal `n_take` here, ANY zero-weight frame in the
       pool risks that crash the moment padding is needed. Forcing the
       whole tier to weight=1.0 keeps "every candidate has positive weight"
       trivially true without coupling this function to that backend's
       internals -- and once real signal is this sparse, "scored 0.05" vs.
       "scored 0" isn't reliable enough to weight-differentiate anyway.

    All three tiers hand their pool to the SAME downstream
    `weighted_kmeans.select(..., k=k, ...)` call every caller already makes
    -- that function already degrades `k_effective = min(k, M)` gracefully
    and handles `M == 0`, so nothing about it needs to change; this function
    only decides which candidates and weights it receives.

    Returns (candidate_embeddings [P,D], candidate_weights [P],
    candidate_frame_indices [P], tier, candidate_scores [P]). Frame-index
    order is always ascending regardless of tier (Tiers 2/3 re-sort after
    picking), matching Tier 1's natural order, so `frame_indices` is never a
    surprise to read. `candidate_scores` is the REAL per-candidate detector
    score (`scores[idx]`) in every tier -- equal to `candidate_weights` in
    PRIMARY/RECOVERED (where the weight already IS the real score), but
    distinct from it in UNIFORM_FALLBACK, where `candidate_weights` is forced
    to 1.0 (see that branch's docstring) while `candidate_scores` keeps the
    true, possibly-zero confidence. This is what lets a downstream quality
    metric (e.g. `scan_quality_score`) report the real signal even in the
    fallback tier without perturbing the k-means weights themselves.
    """
    T = scores.shape[0]
    D = embeddings.shape[1] if embeddings.ndim == 2 else 0
    if T == 0:
        return (np.zeros((0, D), dtype=np.float32), np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64), TIER_PRIMARY, np.zeros((0,), dtype=np.float32))

    n_take = min(k, T)

    above_alpha = np.where(scores >= alpha)[0]
    if above_alpha.size >= n_take:
        idx = above_alpha
        tier = TIER_PRIMARY
        chosen_weights = scores[idx]
    else:
        above_zero = np.where(scores > 0)[0]
        if above_zero.size >= n_take:
            ranked = above_zero[np.argsort(-scores[above_zero])]
            idx = np.sort(ranked[:n_take])
            tier = TIER_RECOVERED
            chosen_weights = scores[idx]
        else:
            # Real signal (however sparse) can't fill the pool alone -- take
            # all of it, then pad with a uniform time-sample of the
            # remaining (score == 0) frames to reach exactly n_take.
            zero_idx = np.setdiff1d(np.arange(T), above_zero, assume_unique=True)
            n_pad = n_take - above_zero.size    # > 0 here, and <= zero_idx.size (n_take <= T)
            pad_positions = np.unique(np.linspace(0, zero_idx.size - 1, n_pad).round().astype(np.int64))
            pad_idx = zero_idx[pad_positions]
            idx = np.sort(np.concatenate([above_zero, pad_idx]).astype(np.int64))
            tier = TIER_UNIFORM_FALLBACK
            chosen_weights = np.ones(idx.shape[0], dtype=np.float32)

    return (embeddings[idx].astype(np.float32), chosen_weights.astype(np.float32),
            frame_indices[idx].astype(np.int64), tier, scores[idx].astype(np.float32))


# --------------------------------------------------------------------------- #
# Detector loading (mirrors sweep_inference.load_detector)                      #
# --------------------------------------------------------------------------- #
def load_detector(cfg: EmbeddingConfig):
    """Build the Faster R-CNN and load ``best_reduced_faster_rcnn.pth``. Returns (model, device).

    Imported lazily so this module (and its smoke test) doesn't require torch
    detection deps at import time beyond what's already needed above.
    """
    import torch

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    from src.detector_training.models.faster_rcnn import build_reduced_faster_rcnn  # noqa: E402

    model = build_reduced_faster_rcnn(num_classes=NUM_CLASSES, pretrained_backbone=False)
    ckpt = torch.load(cfg.checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state)
    model.to(device).eval()

    epoch = ckpt.get("epoch", "?") if isinstance(ckpt, dict) else "?"
    mAP = ckpt.get("mAP", "?") if isinstance(ckpt, dict) else "?"
    print(f"  Loaded detector from epoch {epoch} (mAP={mAP})")
    return model, device


# --------------------------------------------------------------------------- #
# Embedder                                                                      #
# --------------------------------------------------------------------------- #
def frame_to_tensor(frame: np.ndarray) -> torch.Tensor:
    """Grayscale/RGB frame -> 3-channel float [0, 1] tensor [3, H, W] (CPU, no
    device placement -- callers move it themselves, e.g. after batching).

    Integer inputs are treated as [0, 255]; float inputs are expected in
    [0, 1] (values > 1 are scaled by 255 as a fallback).

    Public and standalone (not just a `DetectorEmbedder` method) so other
    callers needing the exact same raw-frame -> model-ready-tensor convention
    -- e.g. `src/data/dataset.py`, which re-encodes the K *selected* frames
    through a second, trainable encoder -- don't re-implement or drift from
    this logic.
    """
    import torch

    f = np.asarray(frame)
    if f.ndim == 3 and f.shape[-1] == 1:
        f = f[..., 0]
    elif f.ndim == 3 and f.shape[-1] != 3:
        raise ValueError(f"frame must be [H,W], [H,W,1] or [H,W,3]; got {f.shape}")
    elif f.ndim not in (2, 3):
        raise ValueError(f"frame must be 2-D or 3-D; got shape {f.shape}")

    is_int = np.issubdtype(f.dtype, np.integer)
    f = f.astype(np.float32)
    if is_int or f.max() > 1.0:
        f = f / 255.0

    t = torch.from_numpy(np.ascontiguousarray(f))
    if t.ndim == 2:                              # gray -> 3ch
        t = t.unsqueeze(0).repeat(3, 1, 1)
    else:                                        # [H,W,3] -> [3,H,W]
        t = t.permute(2, 0, 1).contiguous()
    return t


class DetectorEmbedder:
    """Wraps a frozen detector: runs frames through it and returns detections +
    global-average-pooled 256-d backbone embeddings.

    Usage:
        with DetectorEmbedder.from_checkpoint(cfg) as embedder:
            sweep = embedder.embed_sweep(frames)          # frames: [T, H, W]
    """

    def __init__(self, model: "torch.nn.Module", cfg: EmbeddingConfig,
                 device: Optional["torch.device"] = None):
        import torch

        self.cfg = cfg
        self.device = device or torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self._pooled: Optional[np.ndarray] = None
        self._handle = self.model.backbone.register_forward_hook(self._hook)

    @classmethod
    def from_checkpoint(cls, cfg: EmbeddingConfig) -> "DetectorEmbedder":
        model, device = load_detector(cfg)
        return cls(model, cfg, device)

    # -- hook -------------------------------------------------------------- #
    def _hook(self, module, inputs, output) -> None:
        """Capture the backbone feature map and GAP it to [B, 256]."""
        feat = output["0"] if isinstance(output, dict) else output  # defensive
        self._pooled = feat.mean(dim=(2, 3)).detach().cpu().numpy()   # [B, 256]

    # -- input prep -------------------------------------------------------- #
    def _frame_to_tensor(self, frame: np.ndarray) -> "torch.Tensor":
        """Raw frame -> letterbox-padded, MobileNetV3-normalized, device-placed
        tensor ready for the detector. Builds on the public `frame_to_tensor`
        (native-resolution [0,1] conversion) and adds the detector-specific
        letterbox+normalize step on top - `frame_to_tensor` itself stays
        untouched since src/data/dataset.py depends on its raw/native-res
        contract for the separate trainable GA/EFW encoder."""
        from dataset import preprocess_frame_for_detector   # lazy: see module docstring

        raw = frame_to_tensor(frame)
        target = (self.cfg.detector_input_size, self.cfg.detector_input_size)
        return preprocess_frame_for_detector(raw, target).to(self.device)

    # -- main -------------------------------------------------------------- #
    def embed_sweep(self, frames: np.ndarray,
                    frame_indices: Optional[Sequence[int]] = None) -> SweepEmbeddings:
        """Run the detector over a sweep's frames.

        Args:
            frames: ``[T, H, W]`` (grayscale) or ``[T, H, W, 3]``.
            frame_indices: optional source indices for each frame (default 0..T-1).

        Returns:
            SweepEmbeddings with per-frame detections and the K-means
            CANDIDATE POOL chosen by `select_candidate_pool` (see its
            docstring -- this is `>= self.cfg.k` frames above alpha in the
            common case, but widens below alpha, or falls back to uniform
            time-sampling, for a sweep that doesn't have enough).
        """
        import torch   # lazy -- keeps this module importable without torch (see module docstring)

        alpha = self.cfg.confidence_threshold
        n = len(frames)
        idxs = list(range(n)) if frame_indices is None else [int(i) for i in frame_indices]
        if len(idxs) != n:
            raise ValueError(f"frame_indices length {len(idxs)} != n_frames {n}")

        all_frames: List[FrameEmbedding] = []
        all_embeddings: List[np.ndarray] = []
        all_scores: List[float] = []
        all_frame_idx: List[int] = []

        with torch.no_grad():
            for start in range(0, n, self.cfg.batch_size):
                batch = frames[start:start + self.cfg.batch_size]
                tensors = [self._frame_to_tensor(fr) for fr in batch]
                dets = self.model(tensors)           # hook fires -> self._pooled [B, 256]
                pooled = self._pooled

                for j, det in enumerate(dets):
                    fidx = idxs[start + j]
                    boxes = det["boxes"].detach().cpu().numpy()
                    labels = det["labels"].detach().cpu().numpy()
                    scores = det["scores"].detach().cpu().numpy()

                    max_score = float(scores.max()) if scores.size else 0.0
                    passed = max_score >= alpha
                    keep = scores >= alpha
                    emb = pooled[j].astype(np.float32)   # ALWAYS retained -- see FrameEmbedding's docstring

                    all_frames.append(FrameEmbedding(
                        frame_idx=fidx,
                        boxes=boxes[keep],
                        labels=labels[keep],
                        scores=scores[keep],
                        passed=passed,
                        max_score=max_score,
                        embedding=emb,
                    ))
                    all_embeddings.append(emb)
                    all_scores.append(max_score)
                    all_frame_idx.append(fidx)

        n_passed = sum(1 for f in all_frames if f.passed)
        embeddings_arr = (np.stack(all_embeddings).astype(np.float32) if all_embeddings
                         else np.zeros((0, self.cfg.embedding_dim), dtype=np.float32))
        scores_arr = np.asarray(all_scores, dtype=np.float32)
        frame_idx_arr = np.asarray(all_frame_idx, dtype=np.int64)

        embeddings, weights, chosen_frame_idx, tier, candidate_scores = select_candidate_pool(
            scores_arr, embeddings_arr, frame_idx_arr, k=self.cfg.k, alpha=alpha,
        )

        return SweepEmbeddings(
            frames=all_frames,
            embeddings=embeddings,
            weights=weights,
            frame_indices=chosen_frame_idx,
            n_frames=n,
            n_passed=n_passed,
            tier=tier,
            scores=candidate_scores,
        )

    # -- lifecycle --------------------------------------------------------- #
    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> "DetectorEmbedder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
#                                                                                #
# The torch.nn.Module fixtures below are defined lazily (inside a function,    #
# not at module level) so importing this module never requires torch -- only  #
# actually running the smoke test (or other modules' own smoke tests that      #
# reuse `make_fake_detector`, e.g. precompute_selection.py) does. Keeps the    #
# numpy-only device path (src/deploy/device_pipeline.py) able to               #
# `import src.selection.embeddings` for `select_candidate_pool` alone without  #
# pulling in torch/torchvision.                                                #
# --------------------------------------------------------------------------- #
def make_fake_detector():
    """Build a fresh instance of the smoke-test fake detector (torch imported
    only here, and only when this factory is actually called). Faithful
    stand-in for the torchvision FasterRCNN interface, for CPU tests: mirrors
    the real contract (``.backbone`` returns a Tensor ``[B, 256, h, w]`` so
    the hook path is identical, ``__call__(list[[3,H,W]])`` returns a list of
    ``{boxes, labels, scores}`` dicts in input order). The frame's max score
    is a deterministic function of its mean intensity, so pass/fail is
    controllable and independent of batching.

    Shared across this module's own `_smoke_test` and other modules' smoke
    tests (e.g. `precompute_selection.py`) that need a cheap, real (non-mocked)
    `DetectorEmbedder`-compatible model -- kept as ONE factory rather than a
    module-level class so no caller can trigger a torch import just by
    importing `embeddings.py`.
    """
    import torch

    class _FakeDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.backbone = torch.nn.Conv2d(3, 256, kernel_size=3, stride=16, padding=1)

        def forward(self, images):
            x = torch.stack(images, dim=0)      # same-size frames in the test
            _ = self.backbone(x)                # triggers the forward hook -> [B,256,h,w]
            dets = []
            for b in range(x.shape[0]):
                m = float(x[b].mean().clamp(0.0, 0.99))
                dets.append({
                    "boxes": torch.tensor([[10., 10., 50., 50.], [20., 20., 40., 60.]]),
                    "labels": torch.tensor([LABEL_TO_IDX["head"], LABEL_TO_IDX["chest"]]),
                    "scores": torch.tensor([m, max(m - 0.1, 0.01)]),
                })
            return dets

    return _FakeDetector()


def make_zero_score_detector():
    """A detector that NEVER produces any detection, on any input -- for
    exercising Tier 3 (uniform_fallback) directly and unambiguously, rather
    than relying on `make_fake_detector`'s intensity-based scoring to hit
    exactly 0.0 by coincidence. Lazy factory for the same reason as
    `make_fake_detector` -- see its docstring."""
    import torch

    class _ZeroScoreDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Conv2d(3, 256, kernel_size=3, stride=16, padding=1)

        def forward(self, images):
            x = torch.stack(images, dim=0)
            _ = self.backbone(x)   # hook still fires -> embeddings are still available
            return [{"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long),
                    "scores": torch.zeros(0)} for _ in range(x.shape[0])]

    return _ZeroScoreDetector()


def make_sparse_detector():
    """Like `make_fake_detector` (score = clamped mean intensity) but a frame
    only produces a detection AT ALL if its mean intensity clears a small
    DETECTION_FLOOR -- real detectors don't emit deceptively-precise
    near-zero scores, they just don't fire below their own internal floor. A
    perfectly black frame normalizes to a negative pre-clamp mean, so it
    clamps to exactly 0.0 and hits the "no detection" branch.

    For exercising Tier 3's MIXED case: a couple of real, sub-alpha (but
    genuinely > 0) detections plus uniformly-sampled padding for the rest --
    as opposed to `make_zero_score_detector`'s fully-empty-everywhere case.
    Lazy factory for the same reason as `make_fake_detector` -- see its
    docstring."""
    import torch

    class _SparseDetector(torch.nn.Module):
        DETECTION_FLOOR = 0.05

        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Conv2d(3, 256, kernel_size=3, stride=16, padding=1)

        def forward(self, images):
            x = torch.stack(images, dim=0)
            _ = self.backbone(x)
            dets = []
            for b in range(x.shape[0]):
                m = float(x[b].mean().clamp(0.0, 0.99))
                if m > self.DETECTION_FLOOR:
                    dets.append({"boxes": torch.tensor([[10., 10., 50., 50.]]),
                                 "labels": torch.tensor([LABEL_TO_IDX["head"]]),
                                 "scores": torch.tensor([m])})
                else:
                    dets.append({"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long),
                                 "scores": torch.zeros(0)})
            return dets

    return _SparseDetector()


def _smoke_test() -> None:
    import torch
    from dataset import preprocess_frame_for_detector   # lazy, see module docstring

    torch.manual_seed(0)
    H, W, T = 96, 72, 10
    ALPHA_PASS, ALPHA_FAIL = 204, 25       # uint8 -> ~0.80 (pass) / ~0.10 (fail, but > 0)

    frames = np.empty((T, H, W), dtype=np.uint8)
    for i in range(T):
        frames[i] = ALPHA_PASS if i % 2 == 0 else ALPHA_FAIL   # even pass, odd fail
    expected_pass = [i for i in range(T) if i % 2 == 0]

    # --- 1. Tier 1 (primary): k <= passing count -> EXACT historical behavior ---
    cfg = EmbeddingConfig(device="cpu", batch_size=3, k=4)   # k=4 <= 5 passing -> Tier 1
    with DetectorEmbedder(make_fake_detector(), cfg, device=torch.device("cpu")) as embedder:
        res = embedder.embed_sweep(frames)

    assert len(res.frames) == T, "one record per processed frame"
    assert res.n_frames == T and res.n_passed == len(expected_pass)
    assert res.tier == TIER_PRIMARY
    assert res.embeddings.shape == (len(expected_pass), cfg.embedding_dim)
    assert res.weights.shape == (len(expected_pass),)
    assert res.frame_indices.shape == (len(expected_pass),)
    assert res.frame_indices.tolist() == expected_pass, "embedding order tracks frame order"

    # embedding is now ALWAYS populated, even for a failing frame (the point of this change)
    for fr in res.frames:
        assert fr.embedding is not None and fr.embedding.shape == (cfg.embedding_dim,)
        if fr.frame_idx in expected_pass:
            assert fr.passed
            assert fr.boxes.shape == (2, 4) and fr.scores.min() >= cfg.confidence_threshold
        else:
            assert not fr.passed
            assert fr.boxes.shape == (0, 4) and fr.scores.shape == (0,)
            assert fr.max_score > 0, "this fixture's failing frames still score > 0 (sub-alpha, not zero)"

    pass_frame = np.full((H, W), ALPHA_PASS, dtype=np.uint8)
    target = (cfg.detector_input_size, cfg.detector_input_size)
    expected_weight = preprocess_frame_for_detector(frame_to_tensor(pass_frame), target).mean().clamp(0.0, 0.99).item()
    assert np.allclose(res.weights, expected_weight, atol=1e-3)
    assert res.scores.shape == res.weights.shape
    assert np.array_equal(res.scores, res.weights), "primary tier: scores ARE the weights (real score, untouched)"
    print(f"[1/5] Tier 1 (primary) OK: {len(expected_pass)} passing >= k={cfg.k} -> pool is exactly the "
          f"passing frames (unchanged); every processed frame's embedding is now retained regardless of pass/fail; "
          f"scores == weights exactly")

    # --- 2. Tier 2 (recovered): k > passing count, but failing frames still score > 0 ---
    cfg2 = EmbeddingConfig(device="cpu", batch_size=3, k=16)   # k=16 > 5 passing -> Tier 2
    with DetectorEmbedder(make_fake_detector(), cfg2, device=torch.device("cpu")) as embedder2:
        res2 = embedder2.embed_sweep(frames)
    assert res2.tier == TIER_RECOVERED
    assert res2.n_passed == len(expected_pass), "n_passed is the alpha-pass count, unaffected by pool widening"
    assert res2.embeddings.shape[0] == min(cfg2.k, T) == T, "widened to take all 10 (every frame scores > 0 here)"
    assert res2.frame_indices.tolist() == list(range(T))
    assert not np.allclose(res2.weights, res2.weights[0]), \
        "recovered weights must reflect REAL per-frame scores, not be forced to one uniform value"
    assert np.array_equal(res2.scores, res2.weights), "recovered tier: scores ARE the weights too"
    print(f"[2/5] Tier 2 (recovered) OK: only {len(expected_pass)} passing (< k={cfg2.k}) -> widened to "
          f"{res2.embeddings.shape[0]} frames, weighted by real (including sub-alpha) scores; scores == weights")

    # --- 3. Tier 3 (uniform_fallback): a detector that finds nothing anywhere ---
    with DetectorEmbedder(make_zero_score_detector(), cfg2, device=torch.device("cpu")) as embedder3:
        res3 = embedder3.embed_sweep(frames)
    assert res3.tier == TIER_UNIFORM_FALLBACK
    assert res3.n_passed == 0
    assert res3.embeddings.shape[0] == min(cfg2.k, T)
    assert np.allclose(res3.weights, 1.0), "uniform fallback forces weight=1.0 (no real score to rank by)"
    assert np.allclose(res3.scores, 0.0), \
        "uniform fallback: the REAL scores stay 0.0 even though weights are forced to 1.0 -- this is the " \
        "signal scan_quality_score must read instead of weights"
    expected_uniform_idx = np.unique(np.linspace(0, T - 1, min(cfg2.k, T)).round().astype(np.int64))
    assert res3.frame_indices.tolist() == expected_uniform_idx.tolist()
    print(f"[3/5] Tier 3 (uniform_fallback) OK: zero detections anywhere -> {res3.embeddings.shape[0]} "
          f"uniformly time-spaced frames, weight forced to 1.0 but real scores stay 0.0, "
          f"indices={res3.frame_indices.tolist()}")

    # --- 4. degenerate: T < k in uniform fallback still degrades gracefully, no crash ---
    tiny = np.full((3, H, W), ALPHA_FAIL, dtype=np.uint8)
    with DetectorEmbedder(make_zero_score_detector(), cfg2, device=torch.device("cpu")) as embedder4:
        res4 = embedder4.embed_sweep(tiny)
    assert res4.tier == TIER_UNIFORM_FALLBACK
    assert res4.embeddings.shape[0] == 3
    print(f"[4/5] T < k in uniform_fallback OK: T=3 < k={cfg2.k} -> takes all 3, no crash")

    # --- 5. Tier 3 MIXED case: a couple of real (sub-alpha) detections, everything
    #        else genuinely undetected -- pool must still reach exactly k, must
    #        retain the real detections (never dropped in favor of padding), and
    #        must force weight=1.0 across the WHOLE pool (including the real ones),
    #        per this tier's numpy_torch-multinomial-safety rationale ---
    T5 = 30
    hot_positions = [5, 20]
    SPARSE_HOT = 160   # uint8 -> clamped mean ~0.10: above _SparseDetector's DETECTION_FLOOR
                        # (0.05) but still sub-alpha (< 0.25) -- unlike ALPHA_FAIL (25), whose
                        # post-normalization mean is actually NEGATIVE (clamps to exactly 0.0)
    frames5 = np.zeros((T5, H, W), dtype=np.uint8)   # black by default -> exactly 0 score
    for i in hot_positions:
        frames5[i] = SPARSE_HOT                       # real, sub-alpha, nonzero score
    with DetectorEmbedder(make_sparse_detector(), cfg2, device=torch.device("cpu")) as embedder5:
        res5 = embedder5.embed_sweep(frames5)
    assert res5.tier == TIER_UNIFORM_FALLBACK
    assert res5.n_passed == 0
    assert res5.embeddings.shape[0] == cfg2.k, f"pool must still reach k={cfg2.k}, got {res5.embeddings.shape[0]}"
    assert set(hot_positions).issubset(set(res5.frame_indices.tolist())), \
        "the sparse real detections must always be included, never displaced by padding"
    assert np.allclose(res5.weights, 1.0), \
        "mixed tier-3 pool forces weight=1.0 even for the real (sub-alpha) detections -- see docstring"
    hot_pos_in_pool = [np.where(res5.frame_indices == h)[0][0] for h in hot_positions]
    assert np.all(res5.scores[hot_pos_in_pool] > 0.0), \
        "the sparse real (sub-alpha) detections' true scores must survive in `scores` even though " \
        "`weights` forces them to 1.0 -- this is exactly what makes scan_quality_score discriminative here"
    non_hot_pos = [i for i in range(res5.scores.shape[0]) if i not in hot_pos_in_pool]
    assert np.allclose(res5.scores[non_hot_pos], 0.0), "the padding frames' real scores stay 0.0"
    print(f"[5/5] Tier 3 MIXED case OK: only {len(hot_positions)} real (sub-alpha) detections in T={T5} "
          f"-> padded with uniform time-sampling to reach exactly k={cfg2.k}, "
          f"real detections {hot_positions} retained, all weights forced to 1.0 but real scores "
          f"({res5.scores[hot_pos_in_pool].tolist()}) survive in `scores`")

    print("\n[smoke] embeddings.py OK")
    print(f"  n_frames={res.n_frames}  n_passed={res.n_passed}")
    print(f"  embeddings={res.embeddings.shape} dtype={res.embeddings.dtype}")
    print(f"  weights={res.weights.shape}  frame_indices={res.frame_indices.tolist()}")
    print(f"  mean per-frame embedding L2 norm = {np.linalg.norm(res.embeddings, axis=1).mean():.4f}")


if __name__ == "__main__":
    _smoke_test()