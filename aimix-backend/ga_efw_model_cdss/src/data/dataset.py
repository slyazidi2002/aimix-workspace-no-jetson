"""
This file is yields, per sweep, selected-frame data + (ga_days, efw_grams) 
+ metadata, two-pass friendly (patient_id carried on every item so sweep-level
predictions can later be grouped back to subject level).

Manifest parsing (`SweepRecord`/`SubjectRecord`, `group_by_patient`, the
trimester helper) now lives in `manifest.py`, and NPZ/MP4 frame loading in
`frame_source.py` -- both re-exported here for convenience so existing
`from src.data.dataset import ...` call sites keep working. `ground_truth.py`
(EFW resolution: biometry vs. Marsál back-calculation) is still not built --
this module consumes an already-resolved `efw_grams` column, it doesn't
compute one.

The actual point of this module -- and the reason it composes Step 2 for the
first time -- is `SweepDataset.__getitem__`, which runs the *real* selection
pipeline live: frozen detector (`selection/embeddings.py`) -> confidence-
weighted K-means (`selection/weighted_kmeans.py`) -> selection-uncertainty
metadata (`selection/selection_uncertainty.py`) -> maps the chosen K
representative indices back to actual raw pixels (not the frozen detector's
960-d embeddings -- the joint model's encoder is a separate trainable network,
see `models/encoders.py`) -> pads to a fixed K with a boolean mask.

Every item also carries `scan_quality_score` and `mean_jaccard` -- selection-
uncertainty metadata that now flows all the way from Step 2 into the training
data pipeline, so it can be logged per epoch and later joined against the
subject-level variance decomposition (e.g. does low scan quality correlate
with high prediction error). `n_restarts=1` is the default here, matching
`weighted_kmeans.py`'s own production default: running K-means (and
potentially the trainable encoder) N times *inside every SGD step* would be a
real, unnecessary training-time cost, on top of the inference-time cost this
was already flagged for (see `docs/design_notes.md`). Restarts stay available
as a constructor argument for building a dedicated ablation/analysis dataset
later, just not as the training default.

`selection_cache_dir` (optional constructor arg): once selection is
deterministic (fixed seed, frozen `.eval()` detector -- see `weighted_kmeans.select`),
recomputing it live on every epoch/trial is pure waste. If given, `__getitem__`
looks up a precomputed `<video_stem>.npz` (written once by
`src.selection.precompute_selection`, from Stage 1's already-saved detector
output) containing the K representative frames' raw pixels + selection
metadata directly -- no detector forward pass, no video decode, no K-means, on
a cache hit. Config parity (k/confidence_threshold/checkpoint_path/seed) is
checked once at construction, not per-item; a mismatch raises immediately
rather than silently falling back for the whole run. A cache MISS (or no
`selection_cache_dir`, or `n_restarts>1` for the ablation use case) falls
through to the exact live-recompute path unchanged -- see `_init_selection_cache`
and `__getitem__`.

Known limitation: `embedder` wraps a live `nn.Module` with a registered
forward hook, shared across every `__getitem__` call -- correct and required
(reloading the frozen detector per item would be enormously wasteful), but
this has only been used/tested with `num_workers=0` for the LIVE path. On a
cache hit, `__getitem__` never touches `embedder` at all, so multi-worker
`DataLoader` is safe there -- see `trainer.py`'s `num_workers` gate, which
requires a 100% cache hit rate before enabling it (a fork'd worker hitting the
CUDA-resident detector on a cache miss is a crash risk, not just a slowdown).

Run the synthetic smoke test:  ``python -m src.data.dataset``
"""
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.manifest import (  # noqa: F401 -- re-exported for existing call sites
    SweepRecord, SubjectRecord, trimester, parse_manifest, group_by_patient,
    subjects_df_from_records, validate_manifest,
)
from src.data.frame_source import load_sweep_frames  # noqa: F401 -- re-exported
from src.selection.embeddings import DetectorEmbedder, frame_to_tensor
from src.selection.weighted_kmeans import select
from src.selection.selection_uncertainty import compute_selection_uncertainty


# --------------------------------------------------------------------------- #
# SweepDataset                                                                  #
# --------------------------------------------------------------------------- #
def _augment_sweep_frames(frames: torch.Tensor) -> torch.Tensor:
    """`frames`: [k_eff, 3, H, W] float32 in [0,1] (already through
    `frame_to_tensor`). Adapted from `detector_training/dataset.py`'s
    already-validated ultrasound augmentation set (same imaging domain), minus
    box-coordinate bookkeeping -- this is pure regression, no boxes to track.

    Rotation/brightness/contrast/gamma/horizontal-flip are each drawn ONCE
    per call and applied identically to every one of the k_eff frames
    (`torchvision.transforms.functional` ops accept a batched leading dim, so
    one call transforms the whole sweep at once) -- one scan session has one
    gain/orientation setting, not a different random one per frame. Speckle
    noise is the one deliberate exception: `torch.randn_like(frames)` already
    draws i.i.d. values per element (so independently per frame) with no
    extra looping needed -- real sensor speckle is i.i.d. per acquisition,
    and sharing one noise draw across all k_eff frames would look
    artificially identical frame-to-frame.

    Draws from the ambient global torch RNG (seeded once via
    `trainer.py::_seed_everything`), matching
    `detector_training/dataset.py`'s own convention exactly -- safe here
    because `num_workers=0` (see class docstring) keeps every `__getitem__`
    call sequential in the main process. Never called for a k_eff==0 sweep
    (nothing to augment) or on padded slots (see `_pad_to_k` -- augmentation
    runs strictly before the zero-pad is concatenated on).
    """
    import torchvision.transforms.functional as TF

    if torch.rand(1).item() < 0.5:
        angle = torch.empty(1).uniform_(-10, 10).item()
        frames = TF.rotate(frames, angle, fill=0.0)
    if torch.rand(1).item() < 0.5:
        frames = TF.adjust_brightness(frames, torch.empty(1).uniform_(0.8, 1.2).item())
    if torch.rand(1).item() < 0.5:
        frames = TF.adjust_contrast(frames, torch.empty(1).uniform_(0.8, 1.2).item())
    if torch.rand(1).item() < 0.5:
        frames = TF.adjust_gamma(frames, torch.empty(1).uniform_(0.7, 1.4).item())
    if torch.rand(1).item() < 0.5:
        frames = torch.flip(frames, dims=[-1])   # horizontal flip (mirrors detector's F.hflip)
    if torch.rand(1).item() < 0.3:
        noise_std = torch.empty(1).uniform_(0.01, 0.03).item()
        frames = (frames + torch.randn_like(frames) * noise_std).clamp(0.0, 1.0)

    return frames


def _load_cache_meta(cache_dir: str) -> Dict:
    """Load `_meta.json` written by `precompute_selection.py::run_precompute` --
    the config a selection cache was built with, so `SweepDataset` can verify
    parity before trusting it (see that module's docstring for why: a k or
    confidence_threshold mismatch invalidates the whole candidate pool, not
    just the final clustering)."""
    meta_path = os.path.join(cache_dir, "_meta.json")
    if not os.path.exists(meta_path):
        raise ValueError(
            f"selection_cache_dir={cache_dir!r} has no _meta.json -- run "
            f"src.selection.precompute_selection first, or pass selection_cache_dir=None"
        )
    with open(meta_path) as f:
        return json.load(f)


def _pad_to_k(
    chosen_frames: np.ndarray, k: int, fallback_hw: Tuple[int, int], augment: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """[k_eff,H,W] raw pixels -> ([k,3,H,W] float32 in [0,1], [k] bool mask).
    `fallback_hw` supplies H,W for the degenerate k_eff==0 case, where there's
    no chosen-frame array to infer a shape from.

    `augment`, if True, calls `_augment_sweep_frames` on the REAL (k_eff)
    frames BEFORE the zero-pad is concatenated on -- this makes "padded slots
    are never touched by augmentation" a structural guarantee (they're
    literally created after augmentation already ran), not something a caller
    has to remember to check.
    """
    k_eff = chosen_frames.shape[0]
    if k_eff > k:
        raise ValueError(f"selection returned {k_eff} frames but k={k}; should never exceed k")

    if k_eff == 0:
        H, W = fallback_hw
        frames = torch.zeros(k, 3, H, W, dtype=torch.float32)
    else:
        real = torch.stack([frame_to_tensor(f) for f in chosen_frames], dim=0)   # [k_eff,3,H,W]
        if augment:
            real = _augment_sweep_frames(real)
        H, W = real.shape[-2:]
        pad = torch.zeros(k - k_eff, 3, H, W, dtype=torch.float32)
        frames = torch.cat([real, pad], dim=0)

    mask = torch.zeros(k, dtype=torch.bool)
    mask[:k_eff] = True
    return frames, mask


class SweepDataset(Dataset):
    """One item = one sweep. See module docstring for what __getitem__ does.

    `augment`, when True, applies `_augment_sweep_frames` to the K selected
    representative frames (never to the raw sweep used for K-means selection
    -- see that function's docstring). Off by default; the training loop
    (`trainer.py::train()`) sets it True for the train dataset, False
    (hardcoded, never configurable) for val -- matching
    `detector_training/dataset.py`'s own val/test convention.
    """

    def __init__(
        self,
        records: List[SweepRecord],
        embedder: DetectorEmbedder,
        k: int = 16,
        n_restarts: int = 1,
        seed: int = 0,
        kmeans_backend: str = "sklearn",
        augment: bool = False,
        selection_cache_dir: Optional[str] = None,
    ):
        self.records = records
        self.embedder = embedder
        self.k = k
        self.n_restarts = n_restarts
        self.seed = seed
        self.kmeans_backend = kmeans_backend
        self.augment = augment

        self.selection_cache_dir = selection_cache_dir
        self.cache_hit_rate: Optional[float] = None
        if selection_cache_dir is not None:
            self._init_selection_cache(selection_cache_dir)

    def _init_selection_cache(self, cache_dir: str) -> None:
        """Verify `cache_dir` was built with THIS dataset's exact config
        (k/confidence_threshold/checkpoint_path/seed) before trusting it, and
        report the hit rate across `self.records` -- consumed by
        `trainer.py`'s `num_workers` gate (a live-compute fallback inside a
        forked worker touching the CUDA-resident detector is a crash risk, so
        num_workers>0 requires a 100% hit rate, not just "cache present")."""
        meta = _load_cache_meta(cache_dir)
        mismatches = []
        if meta["k"] != self.k:
            mismatches.append(f"k: cache={meta['k']} vs dataset={self.k}")
        if abs(meta["confidence_threshold"] - self.embedder.cfg.confidence_threshold) > 1e-9:
            mismatches.append(
                f"confidence_threshold: cache={meta['confidence_threshold']} "
                f"vs dataset={self.embedder.cfg.confidence_threshold}"
            )
        if meta["checkpoint_path"] != self.embedder.cfg.checkpoint_path:
            mismatches.append(
                f"checkpoint_path: cache={meta['checkpoint_path']!r} "
                f"vs dataset={self.embedder.cfg.checkpoint_path!r}"
            )
        if meta["seed"] != self.seed:
            mismatches.append(f"seed: cache={meta['seed']} vs dataset={self.seed}")
        if mismatches:
            raise ValueError(
                f"selection_cache_dir={cache_dir!r} was built with a different config than this "
                f"dataset: {'; '.join(mismatches)}. Re-run precompute_selection.py with matching "
                f"args, or pass selection_cache_dir=None to fall back to live computation."
            )

        n = len(self.records)
        hits = sum(1 for rec in self.records if os.path.exists(self._cache_path(cache_dir, rec)))
        self.cache_hit_rate = hits / n if n > 0 else 1.0
        if hits == 0:
            raise ValueError(
                f"selection_cache_dir={cache_dir!r} matched config but 0/{n} records have a cached "
                f"entry -- likely the wrong cache dir, or precompute was never run for this manifest. "
                f"Pass selection_cache_dir=None if live computation is intended."
            )
        print(f"[SweepDataset] selection cache: {hits}/{n} videos matched "
              f"(k={self.k}, seed={self.seed}, threshold={self.embedder.cfg.confidence_threshold}, "
              f"checkpoint={self.embedder.cfg.checkpoint_path}); "
              f"{n - hits} will fall back to live compute")

    @staticmethod
    def _cache_path(cache_dir: str, rec: SweepRecord) -> str:
        return os.path.join(cache_dir, f"{Path(rec.video_path).stem}.npz")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        cache_path = (self._cache_path(self.selection_cache_dir, rec)
                     if self.selection_cache_dir is not None and self.n_restarts == 1 else None)

        if cache_path is not None and os.path.exists(cache_path):
            with np.load(cache_path) as d:
                chosen_frames = d["frames"]
                # Placeholder (1,1) only for the degenerate k_effective==0 case (a video with
                # literally zero processed frames) -- content is all-zero either way (nothing
                # to pad *from*), so the exact H,W here is arbitrary; sweep_collate_fn pads it
                # up to the batch's real max H,W regardless. Avoids decoding the video just to
                # learn a shape that's never actually used for real pixel content.
                fallback_hw = chosen_frames.shape[1:] if chosen_frames.shape[0] > 0 else (1, 1)
                frames_tensor, mask = _pad_to_k(chosen_frames, self.k, fallback_hw, augment=self.augment)
                # v1 caches (pre cache_version=2) lack selection_tier/chosen_scores -- degrade to
                # a "primary" guess / the weights array rather than KeyError. scan_quality_score
                # itself is unaffected: it was computed and stored at precompute time, so a
                # regenerated (v2) cache already carries the FIXED value; this dataset-side
                # fallback only concerns the two keys this code path reads directly.
                if "selection_tier" in d.files:
                    selection_tier = str(d["selection_tier"])
                    chosen_scores = d["chosen_scores"].astype(np.float32)
                else:
                    selection_tier = "primary"
                    chosen_scores = d["weights"].astype(np.float32)
                return {
                    "frames": frames_tensor,
                    "mask": mask,
                    "patient_id": rec.patient_id,
                    "center": rec.center,
                    "trimester": rec.trimester,
                    "ga_days": torch.tensor(rec.ga_days, dtype=torch.float32),
                    "efw_grams": torch.tensor(rec.efw_grams, dtype=torch.float32),
                    "scan_quality_score": float(d["scan_quality_score"]),
                    "mean_jaccard": float(d["mean_jaccard"]),
                    "n_passed": int(d["n_passed"]),
                    "k_effective": int(d["k_effective"]),
                    "selection_tier": selection_tier,
                    "chosen_scores": chosen_scores,
                    "video_path": rec.video_path,
                }

        # Cache miss (or no cache configured, or n_restarts>1 ablation use) --
        # exact live-recompute path, unchanged.
        raw_frames = load_sweep_frames(rec.video_path)                    # [T,H,W]

        sweep_emb = self.embedder.embed_sweep(raw_frames)
        sel = select(sweep_emb.embeddings, sweep_emb.weights, k=self.k,
                     n_restarts=self.n_restarts, seed=self.seed, backend=self.kmeans_backend)
        uncertainty = compute_selection_uncertainty(sel, sweep_emb.weights)

        if sel.k_effective > 0:
            chosen_raw_idx = sweep_emb.frame_indices[sel.representative_idx]
            chosen_frames = raw_frames[chosen_raw_idx]                       # [k_eff,H,W]
        else:
            chosen_frames = np.zeros((0,) + raw_frames.shape[1:], dtype=raw_frames.dtype)

        frames_tensor, mask = _pad_to_k(chosen_frames, self.k, raw_frames.shape[1:], augment=self.augment)

        return {
            "frames": frames_tensor,
            "mask": mask,
            "patient_id": rec.patient_id,
            "center": rec.center,
            "trimester": rec.trimester,
            "ga_days": torch.tensor(rec.ga_days, dtype=torch.float32),
            "efw_grams": torch.tensor(rec.efw_grams, dtype=torch.float32),
            "scan_quality_score": float(uncertainty.scan_quality_score),
            "mean_jaccard": float(uncertainty.mean_jaccard),
            "n_passed": int(sweep_emb.n_passed),
            "k_effective": int(sel.k_effective),
            "video_path": rec.video_path,
        }


def sweep_collate_fn(batch: List[Dict]) -> Dict:
    """Zero-pads each item's frames to the batch's max (H, W) before stacking
    -- sweeps from different sites/devices can have different native canvas
    sizes (measured via ffprobe across both sites: 500x450, W x H), and the default collate can't stack
    differently-shaped tensors. This pads, it does not resize/rescale, so it
    stays consistent with "no resizing" elsewhere in the pipeline -- though
    note the padded zero border does slightly dilute the encoder's GAP for
    whichever sweeps in a batch needed padding, a small, acknowledged
    approximation (same spirit as the GeneralizedRCNNTransform note in
    `embeddings.py`), not a fully adaptive/masked-pooling fix.
    """
    B = len(batch)
    K = batch[0]["frames"].shape[0]
    max_h = max(item["frames"].shape[-2] for item in batch)
    max_w = max(item["frames"].shape[-1] for item in batch)

    frames = torch.zeros(B, K, 3, max_h, max_w, dtype=torch.float32)
    mask = torch.zeros(B, K, dtype=torch.bool)
    for i, item in enumerate(batch):
        h, w = item["frames"].shape[-2:]
        frames[i, :, :, :h, :w] = item["frames"]
        mask[i] = item["mask"]

    return {
        "frames": frames,
        "mask": mask,
        "patient_id": [item["patient_id"] for item in batch],
        "center": [item["center"] for item in batch],
        "trimester": [item["trimester"] for item in batch],
        "ga_days": torch.stack([item["ga_days"] for item in batch]),
        "efw_grams": torch.stack([item["efw_grams"] for item in batch]),
        "scan_quality_score": torch.tensor([item["scan_quality_score"] for item in batch]),
        "mean_jaccard": torch.tensor([item["mean_jaccard"] for item in batch]),
        "n_passed": torch.tensor([item["n_passed"] for item in batch]),
        "k_effective": torch.tensor([item["k_effective"] for item in batch]),
        "video_path": [item["video_path"] for item in batch],
    }


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import shutil
    import tempfile

    from src.selection.embeddings import EmbeddingConfig, make_fake_detector

    tmp_dir = tempfile.mkdtemp(prefix="dataset_smoke_")
    rng = np.random.default_rng(0)

    # --- write REAL npz files (2 patients, 2 sweeps each, one patient with
    #     a different native canvas size to exercise cross-sweep padding) ---
    def write_npz(name, T, H, W, intensity):
        frames = np.full((T, H, W), intensity, dtype=np.uint8)
        frames += rng.integers(-5, 5, size=frames.shape).clip(0, 255).astype(np.uint8)
        path = os.path.join(tmp_dir, name)
        np.savez(path, frames=frames)
        return path

    rows = [
        {"video_path": write_npz("p1_s1.npz", 20, 96, 72, 220), "patient_id": "p1", "exam_id": "p1", "site": "barcelona", "ga_days": 140.0, "efw_grams": 950.0},
        {"video_path": write_npz("p1_s2.npz", 18, 96, 72, 215), "patient_id": "p1", "exam_id": "p1", "site": "barcelona", "ga_days": 140.0, "efw_grams": 950.0},
        {"video_path": write_npz("p2_s1.npz", 15, 110, 80, 200), "patient_id": "p2", "exam_id": "p2", "site": "rabai", "ga_days": 260.0, "efw_grams": 3200.0},  # different HxW
    ]
    manifest_csv = os.path.join(tmp_dir, "manifest.csv")
    pd.DataFrame(rows).to_csv(manifest_csv, index=False)

    # --- 1. parse_manifest -> group_by_patient -> subjects_df_from_records ---
    records = parse_manifest(manifest_csv)
    assert len(records) == 3
    subjects = group_by_patient(records)
    assert len(subjects) == 2
    assert {s.patient_id for s in subjects} == {"p1", "p2"}
    p1 = next(s for s in subjects if s.patient_id == "p1")
    assert len(p1.sweeps) == 2
    subj_df = subjects_df_from_records(subjects)
    assert set(subj_df.columns) == {"patient_id", "site"} and len(subj_df) == 2
    print(f"[1/8] manifest chain OK: {len(records)} sweeps -> {len(subjects)} subjects "
          f"(p1 has {len(p1.sweeps)} sweeps); subjects_df ready for splits.py")

    # --- inconsistent-patient-data validation ---
    bad_records = records + [SweepRecord("bad.npz", "p1", "p1", "barcelona", 999.0, 950.0)]  # p1's GA disagrees
    try:
        group_by_patient(bad_records)
        raise AssertionError("expected ValueError for inconsistent ga_days across a patient's sweeps")
    except ValueError as e:
        print(f"[validation] inconsistent patient data correctly rejected: {e}")

    # --- 2. trimester boundary exactness ---
    assert trimester(97) == "1st" and trimester(98) == "2nd"
    assert trimester(195) == "2nd" and trimester(196) == "3rd"
    print("[2/8] trimester boundaries exact: 97->1st, 98->2nd, 195->2nd, 196->3rd")

    # --- 3. load_sweep_frames on a real npz file ---
    frames = load_sweep_frames(rows[0]["video_path"])
    assert frames.shape == (20, 96, 72)
    print(f"[3/8] load_sweep_frames OK: real npz round-trip, shape={frames.shape}")

    # --- 4/5. SweepDataset.__getitem__ with the real selection pipeline (fake detector) ---
    embedder = DetectorEmbedder(make_fake_detector(), EmbeddingConfig(device="cpu", confidence_threshold=0.25),
                                device=torch.device("cpu"))
    ds = SweepDataset(records, embedder, k=16, n_restarts=1, seed=0)
    assert len(ds) == 3

    item0 = ds[0]
    K = 16
    assert item0["frames"].shape == (K, 3, 96, 72)
    assert item0["mask"].shape == (K,)
    assert item0["patient_id"] == "p1" and item0["center"] == "barcelona" and item0["trimester"] == "2nd"
    assert 0.0 <= item0["scan_quality_score"] <= 1.0
    assert np.isnan(item0["mean_jaccard"])   # n_restarts=1 -> undefined, not misleadingly 0
    assert item0["k_effective"] <= K
    print(f"[4/8] SweepDataset.__getitem__ OK: frames={tuple(item0['frames'].shape)} "
          f"k_effective={item0['k_effective']}  scan_quality_score={item0['scan_quality_score']:.3f}  "
          f"mean_jaccard={item0['mean_jaccard']} (NaN expected at n_restarts=1)")

    # real-pixel correctness: the tensor's first selected frame must actually
    # match frame_to_tensor() of the corresponding RAW pixel, not some other
    # frame or a synthetic placeholder -- proves the embeddings->kmeans->
    # raw-pixel index mapping is wired correctly end to end, not just shape-correct.
    raw = load_sweep_frames(rows[0]["video_path"])
    sweep_emb = embedder.embed_sweep(raw)
    sel = select(sweep_emb.embeddings, sweep_emb.weights, k=16, n_restarts=1, seed=0)
    uncertainty = compute_selection_uncertainty(sel, sweep_emb.weights)
    if sel.k_effective > 0:
        expected_raw_idx = sweep_emb.frame_indices[sel.representative_idx[0]]
        expected_tensor = frame_to_tensor(raw[expected_raw_idx])
        assert torch.allclose(item0["frames"][0], expected_tensor), \
            "first selected frame's pixels must match the raw frame at its mapped index exactly"
    print("[5/8] raw-pixel mapping verified exactly (not just shape-correct)")

    # --- 6. selection_cache_dir: a hand-built cache (same embedder/select() calls
    #     as the live path, just run once and saved) must reproduce IDENTICAL
    #     k_effective/scan_quality_score/mask, and identical frame CONTENT once
    #     matched by underlying raw frame index -- the cache intentionally stores
    #     frames sorted by ascending raw index (temporal order) rather than
    #     live's cluster-label order, so position-for-position array equality
    #     isn't the right check; index-matched content equality is. ---
    cache_dir = os.path.join(tmp_dir, "selection_cache")
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, "_meta.json"), "w") as f:
        json.dump({"k": 16, "confidence_threshold": embedder.cfg.confidence_threshold,
                   "checkpoint_path": embedder.cfg.checkpoint_path, "seed": 0,
                   "kmeans_backend": "sklearn"}, f)

    live_chosen_raw_idx = (sweep_emb.frame_indices[sel.representative_idx]
                           if sel.k_effective > 0 else np.zeros((0,), dtype=np.int64))
    order = np.argsort(live_chosen_raw_idx)
    cached_raw_idx = live_chosen_raw_idx[order]
    cached_weights = sweep_emb.weights[sel.representative_idx][order]
    stem = Path(rows[0]["video_path"]).stem
    np.savez(
        os.path.join(cache_dir, f"{stem}.npz"),
        frames=raw[cached_raw_idx], chosen_raw_idx=cached_raw_idx, weights=cached_weights,
        k_effective=np.int64(sel.k_effective), scan_quality_score=np.float64(uncertainty.scan_quality_score),
        mean_jaccard=np.float64(uncertainty.mean_jaccard), n_passed=np.int64(sweep_emb.n_passed),
    )

    ds_cached = SweepDataset(records, embedder, k=16, n_restarts=1, seed=0, selection_cache_dir=cache_dir)
    assert ds_cached.cache_hit_rate == 1 / 3, f"only rows[0]'s stem was cached, got {ds_cached.cache_hit_rate}"
    item0_cached = ds_cached[0]

    assert item0_cached["k_effective"] == item0["k_effective"]
    assert np.isclose(item0_cached["scan_quality_score"], item0["scan_quality_score"], equal_nan=True)
    assert torch.equal(item0_cached["mask"], item0["mask"])
    k_eff0 = item0["k_effective"]
    if k_eff0 > 0:
        expected_sorted_tensor = torch.stack([frame_to_tensor(raw[i]) for i in cached_raw_idx])
        assert torch.allclose(item0_cached["frames"][:k_eff0], expected_sorted_tensor), \
            "cached path's real frames must match raw pixels at their recorded (sorted) indices exactly"
        assert torch.all(item0_cached["frames"][k_eff0:] == 0), "padded region must stay zero"
    # config-mismatch guard: a cache built for a different k must raise, not silently misuse
    bad_cache_dir = os.path.join(tmp_dir, "bad_cache")
    os.makedirs(bad_cache_dir, exist_ok=True)
    with open(os.path.join(bad_cache_dir, "_meta.json"), "w") as f:
        json.dump({"k": 8, "confidence_threshold": 0.25, "checkpoint_path": embedder.cfg.checkpoint_path,
                   "seed": 0, "kmeans_backend": "sklearn"}, f)
    try:
        SweepDataset(records, embedder, k=16, n_restarts=1, seed=0, selection_cache_dir=bad_cache_dir)
        raise AssertionError("expected ValueError for k mismatch between cache and dataset config")
    except ValueError as e:
        print(f"[parity check] k mismatch correctly rejected: {e}")
    print(f"[6/8] selection_cache_dir OK: cached path reproduces k_effective={item0_cached['k_effective']}, "
          f"scan_quality_score={item0_cached['scan_quality_score']:.3f}, mask, and exact frame content "
          f"(index-matched, not position-matched) vs. the live path; hit_rate={ds_cached.cache_hit_rate:.2f}")

    # this cache was built above WITHOUT selection_tier/chosen_scores (v1-shaped, no cache_version
    # key) -- exercises the legacy-cache fallback: degrade to "primary" tier / chosen_scores==weights,
    # never KeyError
    assert item0_cached["selection_tier"] == "primary"
    if k_eff0 > 0:
        assert np.allclose(item0_cached["chosen_scores"], cached_weights), \
            "v1 cache: chosen_scores must fall back to weights exactly"
    print("[6b/8] legacy (v1-shaped) cache fallback OK: selection_tier defaults to 'primary', "
          "chosen_scores defaults to weights, no KeyError")

    # --- 7. sweep_collate_fn across DIFFERENT native H,W (p1's sweeps vs p2's) ---
    batch_items = [ds[0], ds[2]]  # p1_s1 (96x72) and p2_s1 (110x80)
    batch = sweep_collate_fn(batch_items)
    assert batch["frames"].shape == (2, K, 3, 110, 80), f"expected padded to max HxW, got {batch['frames'].shape}"
    assert batch["mask"].shape == (2, K)
    assert batch["patient_id"] == ["p1", "p2"]
    assert batch["ga_days"].shape == (2,) and torch.allclose(batch["ga_days"], torch.tensor([140.0, 260.0]))
    # content preserved exactly within the unpadded region for the smaller sweep
    assert torch.allclose(batch["frames"][0, :, :, :96, :72], item0["frames"])
    # padded region for the smaller sweep is exactly zero
    assert torch.all(batch["frames"][0, :, :, 96:, :] == 0) and torch.all(batch["frames"][0, :, :, :, 72:] == 0)
    print(f"[7/8] sweep_collate_fn OK: cross-sweep padding to {tuple(batch['frames'].shape[-2:])}, "
          f"content preserved exactly, padded region verified zero")

    # --- [augment check] augment=False is exactly reproducible; augment=True varies
    #     across draws but never touches the padded (mask==False) region ---
    ds_noaug = SweepDataset(records, embedder, k=16, n_restarts=1, seed=0, augment=False)
    item_a = ds_noaug[0]
    item_b = ds_noaug[0]
    assert torch.allclose(item_a["frames"], item_b["frames"]), \
        "augment=False must be exactly reproducible call to call"

    torch.manual_seed(0)
    ds_aug = SweepDataset(records, embedder, k=16, n_restarts=1, seed=0, augment=True)
    draws = [ds_aug[0]["frames"] for _ in range(5)]
    k_eff = item_a["k_effective"]
    any_differ = any(not torch.allclose(draws[0], d) for d in draws[1:])
    assert any_differ, "augment=True should produce varying output across repeated draws (stochastic augmentation)"
    if k_eff < 16:   # only meaningful when there IS a padded region to check
        for d in draws:
            assert torch.all(d[k_eff:] == 0), \
                "augmentation must never touch the padded (mask==False) slots -- they must stay exactly zero"
    print(f"[augment check] OK: augment=False exactly reproducible; augment=True varies across "
          f"{len(draws)} draws (stochastic, as expected); padded region (k_effective={k_eff}/16) "
          f"verified exactly zero across every draw")

    # --- 7. full integration: DataLoader -> real JointModel forward pass ---
    from torch.utils.data import DataLoader
    from src.models.encoders import build_encoder
    from src.models.joint_model import JointModel, TargetStats
    from src.models.aggregation import AggregationConfig

    loader = DataLoader(ds, batch_size=2, collate_fn=sweep_collate_fn, num_workers=0)
    batch = next(iter(loader))

    stats = TargetStats(ga_mean=196.0, ga_std=28.0, efw_mean=1800.0, efw_std=700.0)
    enc = build_encoder("mobilenetv3-small", pretrained=False)
    model = JointModel(enc, stats, AggregationConfig(method="inverse_variance"))
    out = model(batch["frames"], mask=batch["mask"])
    assert out["mu_ga"].shape == (2,) and torch.isfinite(out["mu_ga"]).all()
    assert out["mu_efw"].shape == (2,) and torch.isfinite(out["mu_efw"]).all()
    print(f"[8/8] full integration OK: DataLoader -> JointModel forward pass, "
          f"mu_ga={out['mu_ga'].tolist()}  mu_efw={out['mu_efw'].tolist()}")

    embedder.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n[smoke] dataset.py OK")


if __name__ == "__main__":
    _smoke_test()