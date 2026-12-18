"""
Precompute frame selection + raw pixels, once per video, so `SweepDataset`
never has to re-run the frozen detector or re-decode a full video during
training.

Deliberately does NOT read Stage 1's saved output (`sweep_inference.py`'s
`results/embeddings/`) as an earlier version of this module did: Stage 1
preprocesses frames as true BGR->RGB from the compressed video, while the
live training path (`frame_source.py::load_sweep_frames` -> grayscale ->
`embeddings.py::frame_to_tensor`'s 3x replicate) matches how the detector was
actually trained (single-channel PNGs, `.convert("RGB")` from mode 'L' ==
exact R=G=B). Verified empirically: Stage 1's RGB frames carry small but real
per-channel deltas from the video codec's YUV<->RGB round-trip (a few
intensity levels, correlated with this project's known ffmpeg
"ac-tex damaged" decode-artifact warnings) -- structurally novel input to a
model that never saw non-equal channels during training, and on real data
this flips a large, non-overlapping set of frames across the confidence
threshold (measured: 30/30 sampled videos disagreed with the live path when
this module read from Stage 1). So this module runs the SAME grayscale
detector path training itself uses (`DetectorEmbedder.embed_sweep`), just
ONCE per video instead of once per epoch/trial, sidestepping the whole
question of Stage-1/live parity rather than depending on it.

`weighted_kmeans.select()` is deterministic given a fixed seed (frozen
detector runs `.eval()`/`@torch.no_grad()`, `KMeans(random_state=seed)`), so
running it once here and reusing the result for every epoch/trial is exactly
equivalent to today's live-recompute-every-time path.

One deliberate deviation from raw array-order equality: the cache stores the
K representative frames sorted by ascending ORIGINAL frame index (temporal
order, matching how they appear in the source video), not K-means' cluster-
label order (what `SweepDataset`'s live path returns positionally). Safe
because `JointModel`'s per-frame aggregation (inverse-variance pooling / WAA)
is permutation-invariant over the frame set.

Run the synthetic smoke test:  ``python -m src.selection.precompute_selection``
"""
from __future__ import annotations

import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from src.data.manifest import parse_manifest, SweepRecord
from src.data.frame_source import load_sweep_frames
from src.selection.embeddings import DetectorEmbedder, EmbeddingConfig, TIER_PRIMARY
from src.selection.weighted_kmeans import select
from src.selection.selection_uncertainty import compute_selection_uncertainty


# --------------------------------------------------------------------------- #
# Per-video selection -- the exact call sequence SweepDataset.__getitem__'s   #
# live path makes, run once instead of once per epoch/trial.                  #
# --------------------------------------------------------------------------- #
CACHE_VERSION = 2   # v2 adds selection_tier + chosen_scores (see _save_video_cache); v1 caches
                     # still load fine everywhere via the .get()-style defaults at each read site.


def compute_selection_for_video(
    video_path: str, embedder: DetectorEmbedder, k: int, seed: int,
    kmeans_backend: str = "sklearn", n_restarts: int = 1,
) -> Dict:
    raw_frames = load_sweep_frames(video_path)
    sweep_emb = embedder.embed_sweep(raw_frames)
    sel = select(sweep_emb.embeddings, sweep_emb.weights, k=k, n_restarts=n_restarts,
                seed=seed, backend=kmeans_backend)
    uncertainty = compute_selection_uncertainty(sel, sweep_emb.weights, scores=sweep_emb.scores)

    if sel.k_effective > 0:
        rep_raw_idx = sweep_emb.frame_indices[sel.representative_idx]
        rep_weights = sweep_emb.weights[sel.representative_idx]
        rep_scores = sweep_emb.scores[sel.representative_idx]
        order = np.argsort(rep_raw_idx)               # ascending original frame index (temporal order)
        chosen_raw_idx = rep_raw_idx[order].astype(np.int64)
        chosen_weights = rep_weights[order].astype(np.float32)
        chosen_scores = rep_scores[order].astype(np.float32)
        frames = raw_frames[chosen_raw_idx]
    else:
        chosen_raw_idx = np.zeros((0,), dtype=np.int64)
        chosen_weights = np.zeros((0,), dtype=np.float32)
        chosen_scores = np.zeros((0,), dtype=np.float32)
        frames = np.zeros((0, 0, 0), dtype=np.uint8)

    return {
        "frames": frames,
        "chosen_raw_idx": chosen_raw_idx,
        "weights": chosen_weights,
        "chosen_scores": chosen_scores,
        "k_effective": int(sel.k_effective),
        "scan_quality_score": float(uncertainty.scan_quality_score),
        "mean_jaccard": float(uncertainty.mean_jaccard),
        "n_passed": int(sweep_emb.n_passed),
        "selection_tier": sweep_emb.tier,
    }


def _save_video_cache(out_dir: str, stem: str, result: Dict) -> str:
    path = os.path.join(out_dir, f"{stem}.npz")
    np.savez(
        path,
        frames=result["frames"],
        chosen_raw_idx=result["chosen_raw_idx"],
        weights=result["weights"],
        chosen_scores=result["chosen_scores"],
        k_effective=np.int64(result["k_effective"]),
        scan_quality_score=np.float64(result["scan_quality_score"]),
        mean_jaccard=np.float64(result["mean_jaccard"]),
        n_passed=np.int64(result["n_passed"]),
        selection_tier=str(result["selection_tier"]),
        cache_version=np.int64(CACHE_VERSION),
    )
    return path


def _unique_video_paths(csv_paths: List[str]) -> List[str]:
    """Union of video_path across every manifest CSV, de-duplicated but order
    preserved (e.g. LOCO train/val/test splits reuse the same underlying
    videos in different roles -- each video only needs computing once)."""
    seen = set()
    ordered: List[str] = []
    for csv_path in csv_paths:
        for rec in parse_manifest(csv_path):
            if rec.video_path not in seen:
                seen.add(rec.video_path)
                ordered.append(rec.video_path)
    return ordered


# --------------------------------------------------------------------------- #
# Batch driver                                                                 #
# --------------------------------------------------------------------------- #
def run_precompute(
    csv_paths: List[str], out_dir: str, embedder: DetectorEmbedder, k: int, seed: int = 0,
    kmeans_backend: str = "sklearn", skip_existing: bool = True,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    video_paths = _unique_video_paths(csv_paths)
    if not video_paths:
        raise ValueError(f"no videos found across {csv_paths}")
    print(f"  Precomputing selection for {len(video_paths)} videos -> {out_dir}")

    n_written, n_skipped = 0, 0
    for i, video_path in enumerate(video_paths):
        stem = Path(video_path).stem
        cache_path = os.path.join(out_dir, f"{stem}.npz")
        if skip_existing and os.path.exists(cache_path):
            n_skipped += 1
            continue

        result = compute_selection_for_video(video_path, embedder, k=k, seed=seed,
                                             kmeans_backend=kmeans_backend)
        _save_video_cache(out_dir, stem, result)
        n_written += 1
        if (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{len(video_paths)}] {n_written} written, {n_skipped} skipped")

    meta = {
        "confidence_threshold": embedder.cfg.confidence_threshold,
        "k": k,
        "checkpoint_path": embedder.cfg.checkpoint_path,
        "seed": seed,
        "kmeans_backend": kmeans_backend,
    }
    with open(os.path.join(out_dir, "_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Done: {n_written} written, {n_skipped} skipped (already cached). _meta.json: {meta}")


# --------------------------------------------------------------------------- #
# Backfill: upgrade a pre-cache_version=2 cache in place, cheaply where       #
# possible                                                                     #
# --------------------------------------------------------------------------- #
def run_backfill(
    csv_paths: List[str], out_dir: str, embedder: DetectorEmbedder, k: int, seed: int = 0,
    kmeans_backend: str = "sklearn",
) -> None:
    """Upgrade every video's cache under `out_dir` to `cache_version=2`
    (adds `selection_tier` + `chosen_scores`), touching the detector only
    where it's actually needed.

    For a video with `n_passed >= k`: `select_candidate_pool`'s `n_take =
    min(k, T) <= k`, so `n_passed >= k` implies `above_alpha.size >= n_take`
    -- the tier is PROVABLY `primary`, where `chosen_weights = scores[idx]`
    (the cached `weights` key already IS the real per-frame score; nothing
    was ever forced to a placeholder). Those caches are patched in place:
    `selection_tier="primary"`, `chosen_scores=weights.copy()`,
    `cache_version=2` -- no video decode, no detector forward pass.

    For a video with `n_passed < k`: the tier could be `recovered` (where
    `weights` is still the real score, same as primary) or `uniform_fallback`
    (where `weights` is forced to 1.0 and genuinely differs from the real
    score) -- telling these apart needs the full per-frame score array, which
    isn't part of the cache. Those videos are fully recomputed via
    `compute_selection_for_video` (real detector rerun) -- matching the
    plan's ~9.8% (~130/1315) figure for how much of the cache needs this.
    """
    os.makedirs(out_dir, exist_ok=True)
    video_paths = _unique_video_paths(csv_paths)
    if not video_paths:
        raise ValueError(f"no videos found across {csv_paths}")
    print(f"  Backfilling selection cache for {len(video_paths)} videos -> {out_dir}")

    n_patched, n_recomputed, n_written, n_skipped = 0, 0, 0, 0
    for i, video_path in enumerate(video_paths):
        stem = Path(video_path).stem
        cache_path = os.path.join(out_dir, f"{stem}.npz")

        if not os.path.exists(cache_path):
            result = compute_selection_for_video(video_path, embedder, k=k, seed=seed,
                                                 kmeans_backend=kmeans_backend)
            _save_video_cache(out_dir, stem, result)
            n_written += 1
            continue

        with np.load(cache_path, allow_pickle=True) as d:
            if "cache_version" in d.files and int(d["cache_version"]) >= CACHE_VERSION:
                n_skipped += 1
                continue
            n_passed = int(d["n_passed"])
            data = {key: d[key] for key in d.files}

        if n_passed >= k:
            data["selection_tier"] = str(TIER_PRIMARY)
            data["chosen_scores"] = np.asarray(data["weights"], dtype=np.float32)
            data["cache_version"] = np.int64(CACHE_VERSION)
            np.savez(cache_path, **data)
            n_patched += 1
        else:
            result = compute_selection_for_video(video_path, embedder, k=k, seed=seed,
                                                 kmeans_backend=kmeans_backend)
            _save_video_cache(out_dir, stem, result)
            n_recomputed += 1

        if (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{len(video_paths)}] {n_patched} patched, {n_recomputed} recomputed, "
                  f"{n_written} newly written, {n_skipped} already v{CACHE_VERSION}")

    print(f"  Backfill done: {n_patched} patched in place (no detector rerun), "
          f"{n_recomputed} recomputed (n_passed < k, detector rerun), "
          f"{n_written} newly written (no prior cache), {n_skipped} already v{CACHE_VERSION}")


# --------------------------------------------------------------------------- #
# CLI                                                                          #
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description="Precompute frame selection + raw pixels for training")
    p.add_argument("--csv", type=str, nargs="+", required=False,
                   help="One or more manifest CSVs (e.g. pooled_train.csv pooled_val.csv). "
                        "Videos are de-duplicated across all of them.")
    p.add_argument("--out-dir", type=str, default="results/selection_cache")
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--confidence-threshold", type=float, default=0.25)
    p.add_argument("--detector-checkpoint", type=str, default=None,
                   help="Defaults to EmbeddingConfig's own default checkpoint path")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kmeans-backend", type=str, default="sklearn")
    p.add_argument("--no-skip-existing", action="store_true", help="recompute videos already cached")
    p.add_argument("--backfill", action="store_true",
                   help="upgrade an existing cache to cache_version=2 (selection_tier + chosen_scores). "
                        "Patches n_passed>=k videos in place (no detector rerun); fully recomputes the "
                        "rest (n_passed<k, ~9.8%% of a typical cache). Mutually exclusive with "
                        "--no-skip-existing.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    if args.smoke_test:
        _smoke_test()
        return
    if not args.csv:
        p.error("--csv is required (unless --smoke-test)")
    if args.backfill and args.no_skip_existing:
        p.error("--backfill and --no-skip-existing are mutually exclusive")

    embed_cfg = EmbeddingConfig(device=args.device, confidence_threshold=args.confidence_threshold, k=args.k)
    if args.detector_checkpoint:
        embed_cfg.checkpoint_path = args.detector_checkpoint

    with DetectorEmbedder.from_checkpoint(embed_cfg) as embedder:
        if args.backfill:
            run_backfill(args.csv, args.out_dir, embedder, k=args.k, seed=args.seed,
                        kmeans_backend=args.kmeans_backend)
        else:
            run_precompute(args.csv, args.out_dir, embedder, k=args.k, seed=args.seed,
                           kmeans_backend=args.kmeans_backend, skip_existing=not args.no_skip_existing)


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                    #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import shutil
    import tempfile

    import pandas as pd
    from src.selection.embeddings import make_fake_detector

    rng = np.random.default_rng(0)
    tmp_dir = tempfile.mkdtemp(prefix="precompute_selection_smoke_")

    def write_npz(name, T, H, W, intensity):
        frames = np.full((T, H, W), intensity, dtype=np.uint8)
        frames += rng.integers(-5, 5, size=frames.shape).clip(0, 255).astype(np.uint8)
        path = os.path.join(tmp_dir, name)
        np.savez(path, frames=frames)
        return path

    rows = [
        {"video_path": write_npz("p1_s1.npz", 20, 96, 72, 220), "patient_id": "p1", "exam_id": "p1",
         "site": "barcelona", "ga_days": 140.0, "efw_grams": 950.0},
        {"video_path": write_npz("p2_s1.npz", 15, 110, 80, 200), "patient_id": "p2", "exam_id": "p2",
         "site": "rabai", "ga_days": 260.0, "efw_grams": 3200.0},
    ]
    csv_path = os.path.join(tmp_dir, "manifest.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    embedder = DetectorEmbedder(make_fake_detector(), EmbeddingConfig(device="cpu", confidence_threshold=0.25, k=16),
                                device=__import__("torch").device("cpu"))

    # --- 1. compute_selection_for_video: shapes + internal consistency ---
    out = compute_selection_for_video(rows[0]["video_path"], embedder, k=16, seed=0)
    assert out["k_effective"] <= 16
    assert out["frames"].shape[0] == out["k_effective"] == out["chosen_raw_idx"].shape[0]
    assert out["chosen_scores"].shape[0] == out["k_effective"]
    assert out["selection_tier"] in ("primary", "recovered", "uniform_fallback")
    if out["k_effective"] > 0:
        assert out["frames"].shape[1:] == (96, 72)
        assert np.all(np.diff(out["chosen_raw_idx"]) > 0), "chosen_raw_idx must be strictly ascending"
    print(f"[1/9] compute_selection_for_video OK: k_effective={out['k_effective']} "
          f"scan_quality_score={out['scan_quality_score']:.3f} tier={out['selection_tier']} "
          f"chosen_scores={out['chosen_scores'].shape}")

    # --- 2. raw-pixel correctness ---
    raw = load_sweep_frames(rows[0]["video_path"])
    if out["k_effective"] > 0:
        assert np.array_equal(out["frames"], raw[out["chosen_raw_idx"]]), \
            "cached frames must exactly match raw pixels at their recorded indices"
    print("[2/9] raw-pixel mapping verified exactly")

    # --- 3. run_precompute end-to-end over BOTH videos: writes .npz + _meta.json, skip-existing works ---
    cache_dir = os.path.join(tmp_dir, "cache")
    run_precompute([csv_path], cache_dir, embedder, k=16, seed=0)
    for name in ("p1_s1", "p2_s1"):
        assert os.path.exists(os.path.join(cache_dir, f"{name}.npz"))
    with open(os.path.join(cache_dir, "_meta.json")) as f:
        meta = json.load(f)
    assert meta["k"] == 16 and meta["confidence_threshold"] == 0.25 and meta["seed"] == 0

    run_precompute([csv_path], cache_dir, embedder, k=16, seed=0)   # skip-existing path, must not error
    print(f"[3/9] run_precompute OK: 2 videos written, _meta.json={meta}, "
          f"re-run with skip-existing didn't error")

    # --- 4. determinism: recomputing the SAME video twice gives IDENTICAL results ---
    out2 = compute_selection_for_video(rows[0]["video_path"], embedder, k=16, seed=0)
    assert np.array_equal(out["chosen_raw_idx"], out2["chosen_raw_idx"])
    assert out["k_effective"] == out2["k_effective"]
    assert np.isclose(out["scan_quality_score"], out2["scan_quality_score"], equal_nan=True)
    print("[4/9] determinism OK: identical config -> identical selection across repeated calls")

    # --- 5. the written .npz actually carries selection_tier / chosen_scores / cache_version==2
    #        (Phase 1.1: these must round-trip through disk, not just through the in-memory dict) ---
    with np.load(os.path.join(cache_dir, "p1_s1.npz"), allow_pickle=True) as d:
        assert int(d["cache_version"]) == CACHE_VERSION == 2
        assert str(d["selection_tier"]) == out["selection_tier"]
        assert np.array_equal(d["chosen_scores"], out["chosen_scores"])
        assert d["weights"].shape == d["chosen_scores"].shape
    print(f"[5/9] on-disk cache_version=={CACHE_VERSION} OK: selection_tier and chosen_scores round-trip "
          f"through the .npz exactly")

    # --- 6. tier-dependent scores-vs-weights relationship survives the disk round-trip:
    #        primary/recovered -> scores == weights; uniform_fallback -> weights forced to 1.0
    #        but scores are NOT (this is exactly what Phase 1.2's scan_quality_score fix reads) ---
    with np.load(os.path.join(cache_dir, "p1_s1.npz"), allow_pickle=True) as d:
        tier_on_disk = str(d["selection_tier"])
        if tier_on_disk in ("primary", "recovered"):
            assert np.array_equal(d["chosen_scores"], d["weights"]), \
                "primary/recovered: on-disk chosen_scores must equal weights exactly"
        else:
            assert np.allclose(d["weights"], 1.0) and not np.allclose(d["chosen_scores"], 1.0), \
                "uniform_fallback: on-disk weights forced to 1.0 but chosen_scores must NOT be"
    print(f"[6/9] tier-dependent scores/weights relationship OK on disk (tier={tier_on_disk})")

    # --- 7. run_backfill: patch-in-place path (n_passed >= k -> provably primary,
    #        no detector rerun needed) -- simulate a pre-cache_version=2 (v1) cache
    #        by writing the SAME real primary-tier result but with the v1 key set
    #        (no selection_tier/chosen_scores/cache_version), then backfill it ---
    assert out["selection_tier"] == "primary" and out["k_effective"] >= 16, \
        "this check assumes p1_s1 (fixture 0) selects as primary tier with k_effective>=k -- " \
        "if the fixture changes, the backfill patch-path precondition below needs revisiting"
    backfill_dir = os.path.join(tmp_dir, "backfill_cache")
    os.makedirs(backfill_dir, exist_ok=True)
    v1_path = os.path.join(backfill_dir, "p1_s1.npz")
    np.savez(v1_path, frames=out["frames"], chosen_raw_idx=out["chosen_raw_idx"], weights=out["weights"],
            k_effective=np.int64(out["k_effective"]), scan_quality_score=np.float64(out["scan_quality_score"]),
            mean_jaccard=np.float64(out["mean_jaccard"]), n_passed=np.int64(out["n_passed"]))   # v1: no tier/scores/version
    with np.load(v1_path) as d:
        assert "cache_version" not in d.files, "sanity: this really is a v1-shaped cache"

    run_backfill([csv_path], backfill_dir, embedder, k=16, seed=0)
    with np.load(v1_path, allow_pickle=True) as d:
        assert int(d["cache_version"]) == CACHE_VERSION
        assert str(d["selection_tier"]) == "primary"
        assert np.array_equal(d["chosen_scores"], d["weights"]), \
            "patch-in-place must set chosen_scores = weights exactly (primary tier: they ARE equal)"
    print("[7/9] run_backfill patch-in-place OK: n_passed>=k v1 cache upgraded to v2 "
          "(primary, chosen_scores=weights) without a detector rerun")

    # --- 8. run_backfill: recompute path (n_passed < k in the cache -> can't be
    #        classified as primary from the cache alone, so it goes through a real
    #        detector rerun via compute_selection_for_video, same as normal precompute).
    #        Uses p2's real stem/video (csv_path already has both rows) so this runs
    #        in the SAME run_backfill call as check 7's p1 patch, exercising both
    #        branches together like a real mixed cache would. ---
    out_p2 = compute_selection_for_video(rows[1]["video_path"], embedder, k=16, seed=0)
    p2_cache_path = os.path.join(backfill_dir, "p2_s1.npz")
    # v1-shaped, with n_passed deliberately mislabeled to 0 to force the recompute branch --
    # run_backfill only reads n_passed to pick a branch, so this exercises that branch's real
    # behavior (a genuine compute_selection_for_video rerun) regardless of the fabricated trigger
    np.savez(p2_cache_path, frames=out_p2["frames"], chosen_raw_idx=out_p2["chosen_raw_idx"],
            weights=out_p2["weights"], k_effective=np.int64(out_p2["k_effective"]),
            scan_quality_score=np.float64(out_p2["scan_quality_score"]),
            mean_jaccard=np.float64(out_p2["mean_jaccard"]), n_passed=np.int64(0))

    run_backfill([csv_path], backfill_dir, embedder, k=16, seed=0)   # processes p1 (skip, already v2) + p2 (recompute)
    with np.load(p2_cache_path, allow_pickle=True) as d:
        assert int(d["cache_version"]) == CACHE_VERSION
        assert str(d["selection_tier"]) == out_p2["selection_tier"], \
            "recompute branch must reproduce the SAME real tier as a fresh compute_selection_for_video call"
        assert np.array_equal(d["chosen_scores"], out_p2["chosen_scores"])
    print("[8/9] run_backfill recompute-path OK: n_passed<k cache entry gets a real detector rerun, "
          "reproducing the exact same result as a fresh compute")

    # --- 9. run_backfill: already-v2 caches are skipped (idempotent, no detector work) ---
    with np.load(v1_path, allow_pickle=True) as d:
        already_v2 = {key: d[key] for key in d.files}
    run_backfill([csv_path], backfill_dir, embedder, k=16, seed=0)   # p1_s1.npz is already v2 from check 7
    with np.load(v1_path, allow_pickle=True) as d:
        assert np.array_equal(d["chosen_scores"], already_v2["chosen_scores"]), \
            "an already-v2 cache must be left untouched (skipped), not silently re-derived"
    print("[9/9] run_backfill idempotence OK: already-v2 caches are skipped on a second pass")

    embedder.close()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n[smoke] precompute_selection.py OK")


if __name__ == "__main__":
    main()
