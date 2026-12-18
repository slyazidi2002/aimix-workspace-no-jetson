"""

Selection-stability metrics and the per-sweep scan-quality score.

Consumes a `weighted_kmeans.SelectionResult` (optionally with `restart_results`
from `n_restarts > 1`) and answers two separate questions:

1. **How stable is the frame selection?** If we reran confidence-weighted
   K-means with a different random init, would we pick the same K frames? This
   needs >= 2 restarts: per-frame selection frequency across restarts, plus
   pairwise Jaccard similarity between each pair of restart representative-sets
   (mean pairwise Jaccard = the overall stability score). This is a *within-sweep*
   uncertainty signal (feeds the diagnostic `within_var` component of the
   three-way variance decomposition, `inference/aggregate.py`) -- it does not
   touch GA/EFW arithmetic; it is about whether frame selection
   itself is on shaky ground for this sweep.

2. **How good was this scan?** The scan-quality score is simply the mean
   detector confidence of the K representative frames from the *primary* run
   (no restarts needed) -- a cheap, model-free "is this sweep worth trusting"
   signal an operator can act on immediately.

The core math (`selection_frequency`, `pairwise_jaccard_matrix`) is written as
plain functions over `List[set[int]]` so it is testable and usable independently
of `weighted_kmeans.SelectionResult` -- e.g. directly against saved restart
frame-index lists. `compute_selection_uncertainty()` is the convenience
entry point that takes a `SelectionResult` + the sweep's confidence weights and
returns everything as one `SweepSelectionUncertainty`.

Convention note: `n_stable` / `n_unstable` use the same thresholds as the
existing inline computation in `embedding_viz.py::plot_kmeans_restarts`
(stable = selected in all N restarts; unstable = selected in >0 but < N//2).
One deliberate divergence from that script: when N < 2 restarts are available,
`embedding_viz.py`'s inline code defaults `mean_jaccard` to 0.0 (empty-list
mean). This module returns `NaN` instead -- 0.0 would silently read as "this
sweep's selection is maximally unstable," which is misleading when stability
simply wasn't measured (production default is `n_restarts=1`). Flag this if you
want strict parity with the older script instead.

Run the synthetic smoke test:  ``python -m src.selection.selection_uncertainty``
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set

import numpy as np

from src.selection.weighted_kmeans import SelectionResult


@dataclass
class SweepSelectionUncertainty:
    """Per-sweep selection stability + scan-quality summary."""

    scan_quality_score: float          # mean detector confidence of the K primary representatives
    frame_selection_freq: np.ndarray   # [M] int, times each frame was a representative across n_restarts
    mean_jaccard: float                # mean pairwise Jaccard across restart rep-sets; NaN if n_restarts < 2
    n_restarts: int                    # number of representative-sets actually compared
    n_stable: int                      # frames selected in ALL n_restarts runs
    n_unstable: int                    # frames selected in >0 but < n_restarts // 2 runs
    pairwise_jaccard: np.ndarray        # [n_restarts, n_restarts] symmetric, diag = 1.0


# --------------------------------------------------------------------------- #
# Pure math: operates on plain lists of representative-index sets              #
# --------------------------------------------------------------------------- #
def selection_frequency(rep_sets: Sequence[Set[int]], n_samples: int) -> np.ndarray:
    """Per-frame count of how many of the given representative-sets include it.

    `rep_sets`: N sets of representative frame indices (each set has size k_effective,
    values in [0, n_samples)).
    Returns: [n_samples] int64 array, freq[i] in [0, N].
    """
    if not rep_sets:
        return np.zeros(n_samples, dtype=np.int64)
    flat = np.fromiter((idx for s in rep_sets for idx in s), dtype=np.int64)
    return np.bincount(flat, minlength=n_samples).astype(np.int64)


def pairwise_jaccard_matrix(rep_sets: Sequence[Set[int]]) -> np.ndarray:
    """[N, N] symmetric Jaccard similarity matrix between representative-sets, diag = 1.0.

    Jaccard(A, B) = |A ∩ B| / |A ∪ B|; 0.0 for two empty sets (no shared frames
    to agree on, by convention rather than 0/0).
    """
    N = len(rep_sets)
    mat = np.eye(N, dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            inter = len(rep_sets[i] & rep_sets[j])
            union = len(rep_sets[i] | rep_sets[j])
            jac = inter / union if union > 0 else 0.0
            mat[i, j] = mat[j, i] = jac
    return mat


def mean_pairwise_jaccard(rep_sets: Sequence[Set[int]]) -> float:
    """Mean of the upper-triangle (i < j) of the pairwise Jaccard matrix.

    NaN if fewer than 2 sets are given -- stability is undefined, not zero.
    """
    N = len(rep_sets)
    if N < 2:
        return float("nan")
    mat = pairwise_jaccard_matrix(rep_sets)
    iu = np.triu_indices(N, k=1)
    return float(mat[iu].mean())


def scan_quality_score(representative_idx: np.ndarray, scores: np.ndarray) -> float:
    """Mean detector confidence of the K representative frames.

    NaN for an empty selection (no frames passed detection) rather than raising,
    so it composes cleanly into per-sweep summary tables/CSVs.

    `scores` MUST be the real per-frame detector confidence, not the k-means
    `sample_weight` -- in `embeddings.py::select_candidate_pool`'s
    `uniform_fallback` tier, `weights` is deliberately forced to 1.0 (for
    k-means multinomial safety, unrelated to scan quality), which used to make
    a sweep the detector found NOTHING in report the maximum possible quality
    score. Callers on the real pipeline pass `SweepEmbeddings.scores` /
    `precompute_selection.py`'s cached `chosen_scores` here, never `weights`.
    """
    if representative_idx.size == 0:
        return float("nan")
    return float(np.asarray(scores, dtype=np.float32)[representative_idx].mean())


# --------------------------------------------------------------------------- #
# Convenience entry point: works directly on a SelectionResult                  #
# --------------------------------------------------------------------------- #
def compute_selection_uncertainty(
    result: SelectionResult, weights: np.ndarray, scores: Optional[np.ndarray] = None,
) -> SweepSelectionUncertainty:
    """Stability + scan-quality summary for one sweep's K-means selection.

    Args:
        result: output of `weighted_kmeans.select(...)`. If it was called with
            `n_restarts > 1`, stability is computed across `result.restart_results`;
            otherwise only the scan-quality score is meaningful (stability fields
            degrade gracefully rather than raising -- see module docstring).
        weights: [M] the k-means `sample_weight` for this sweep's candidate pool
            (the same array passed into `weighted_kmeans.select`). Used ONLY for
            shape validation and as the back-compat fallback for `scores` below
            -- never used as the quality signal itself, since `uniform_fallback`
            forces it to 1.0 regardless of real detector confidence.
        scores: [M] the REAL per-frame detector confidence (e.g.
            `SweepEmbeddings.scores` / cached `chosen_scores`), used for
            `scan_quality_score`. Falls back to `weights` when omitted, for
            back-compat with old call sites -- every production caller on the
            real pipeline passes real scores explicitly.
    """
    M = result.labels.shape[0]
    w = np.asarray(weights, dtype=np.float32)
    if w.shape[0] != M:
        raise ValueError(f"weights length {w.shape[0]} != result.labels length {M}")
    s = np.asarray(weights if scores is None else scores, dtype=np.float32)
    if s.shape[0] != M:
        raise ValueError(f"scores length {s.shape[0]} != result.labels length {M}")

    sqs = scan_quality_score(result.representative_idx, s)

    if result.restart_results:
        rep_sets = [set(r.representative_idx.tolist()) for r in result.restart_results]
    else:
        rep_sets = [set(result.representative_idx.tolist())]
    N = len(rep_sets)

    freq = selection_frequency(rep_sets, M)
    pmat = pairwise_jaccard_matrix(rep_sets) if N >= 2 else np.ones((1, 1), dtype=np.float64)
    mean_jac = mean_pairwise_jaccard(rep_sets)
    n_stable = int(np.sum(freq == N))
    n_unstable = int(np.sum((freq > 0) & (freq < N // 2)))

    return SweepSelectionUncertainty(
        scan_quality_score=sqs,
        frame_selection_freq=freq,
        mean_jaccard=mean_jac,
        n_restarts=N,
        n_stable=n_stable,
        n_unstable=n_unstable,
        pairwise_jaccard=pmat,
    )


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    from src.selection.weighted_kmeans import select

    rng = np.random.default_rng(0)

    # --- 1. pure-math functions in isolation (no SelectionResult involved) ---
    sets = [{0, 1, 2}, {0, 1, 3}, {0, 4, 5}]
    freq = selection_frequency(sets, n_samples=6)
    assert freq.tolist() == [3, 2, 1, 1, 1, 1], freq.tolist()
    mat = pairwise_jaccard_matrix(sets)
    assert mat.shape == (3, 3) and np.allclose(np.diag(mat), 1.0)
    assert np.allclose(mat, mat.T), "Jaccard matrix must be symmetric"
    # {0,1,2} vs {0,1,3}: inter=2, union=4 -> 0.5
    assert np.isclose(mat[0, 1], 0.5)
    mj = mean_pairwise_jaccard(sets)
    assert np.isclose(mj, mat[np.triu_indices(3, k=1)].mean())
    assert np.isnan(mean_pairwise_jaccard([{0, 1}])), "N<2 must be NaN, not 0.0"
    print(f"[1/9] pure-math functions OK: freq={freq.tolist()}  mean_jaccard={mj:.3f}")

    # --- 2. well-separated blobs, n_restarts=10: realistic stability check ---
    def make_blobs(n_blobs, per_blob, dim=960, spread=0.02):
        centers = rng.uniform(-5, 5, size=(n_blobs, dim)).astype(np.float32)
        X = [centers[b] + spread * rng.standard_normal((per_blob, dim)).astype(np.float32)
             for b in range(n_blobs)]
        return np.concatenate(X)

    X = make_blobs(n_blobs=16, per_blob=6)      # M = 96, tight blobs -> high stability expected
    w = rng.uniform(0.5, 1.0, size=X.shape[0]).astype(np.float32)
    res = select(X, w, k=16, n_restarts=10, seed=0, backend="sklearn")
    su = compute_selection_uncertainty(res, w)

    assert su.frame_selection_freq.shape == (X.shape[0],)
    assert su.frame_selection_freq.min() >= 0 and su.frame_selection_freq.max() <= 10
    assert su.pairwise_jaccard.shape == (10, 10)
    assert np.allclose(np.diag(su.pairwise_jaccard), 1.0)
    assert 0.0 <= su.mean_jaccard <= 1.0
    assert su.n_restarts == 10
    assert su.n_stable + su.n_unstable <= X.shape[0]
    assert su.mean_jaccard > 0.8, f"tight, well-separated blobs should be highly stable, got {su.mean_jaccard}"
    print(f"[2/9] 10-restart stability OK: mean_jaccard={su.mean_jaccard:.3f}  "
          f"n_stable={su.n_stable}  n_unstable={su.n_unstable}")

    # --- 3. n_restarts=1 (production default): stability undefined, not zero ---
    res1 = select(X, w, k=16, n_restarts=1, seed=0, backend="sklearn")
    su1 = compute_selection_uncertainty(res1, w)
    assert su1.n_restarts == 1
    assert np.isnan(su1.mean_jaccard), "single-run stability must be NaN, not misleadingly 0.0"
    assert su1.n_stable == res1.k_effective, "every primary representative is trivially 'stable' at N=1"
    assert su1.n_unstable == 0
    assert su1.pairwise_jaccard.shape == (1, 1) and su1.pairwise_jaccard[0, 0] == 1.0
    print(f"[3/9] n_restarts=1 OK: mean_jaccard=NaN (undefined), n_stable={su1.n_stable} (trivial)")

    # --- 4. scan_quality_score is an exact, hand-checkable mean (back-compat path:
    #        scores omitted -> falls back to weights, as before this fix) ---
    rep_idx = res1.representative_idx
    expected_sqs = float(w[rep_idx].mean())
    assert np.isclose(su1.scan_quality_score, expected_sqs)
    # hand-crafted case: known weights, known reps
    hand_w = np.array([0.9, 0.9, 0.1, 0.1], dtype=np.float32)
    hand_reps = np.array([0, 1], dtype=np.int64)
    assert np.isclose(scan_quality_score(hand_reps, hand_w), 0.9)
    print(f"[4/9] scan_quality_score OK: matches mean(weights[representative_idx]) exactly "
          f"({su1.scan_quality_score:.4f}) when scores is omitted (back-compat fallback)")

    # --- 5. empty sweep: no crash, NaN scan-quality, empty freq ---
    empty_res = select(np.zeros((0, 960), np.float32), np.zeros((0,), np.float32), k=16)
    su_empty = compute_selection_uncertainty(empty_res, np.zeros((0,), np.float32))
    assert np.isnan(su_empty.scan_quality_score)
    assert su_empty.frame_selection_freq.shape == (0,)
    print("[5/9] empty-sweep edge case OK: scan_quality_score=NaN, no crash")

    # --- 6. discriminative check: noisy/overlapping data should show LOWER stability
    #        than the tight blobs above, proving mean_jaccard isn't trivially always 1.0 ---
    X_noisy = make_blobs(n_blobs=16, per_blob=6, spread=3.5)   # spread ~ inter-blob distance -> ambiguous
    w_noisy = rng.uniform(0.5, 1.0, size=X_noisy.shape[0]).astype(np.float32)
    res_noisy = select(X_noisy, w_noisy, k=16, n_restarts=10, seed=0, backend="sklearn")
    su_noisy = compute_selection_uncertainty(res_noisy, w_noisy)
    assert su_noisy.mean_jaccard < su.mean_jaccard, (
        f"overlapping-blob stability ({su_noisy.mean_jaccard:.3f}) should be lower than "
        f"tight-blob stability ({su.mean_jaccard:.3f})"
    )
    print(f"[6/9] discriminative check OK: tight blobs jaccard={su.mean_jaccard:.3f} > "
          f"overlapping blobs jaccard={su_noisy.mean_jaccard:.3f}")

    # --- 7. THE REGRESSION WITNESS: uniform_fallback tier -- weights forced to 1.0
    #        (k-means multinomial safety) but REAL scores are 0.0 (detector found
    #        nothing). Before this fix, passing `weights` as the quality signal gave
    #        scan_quality_score == 1.0 (the WORST sweep reporting the BEST score,
    #        and `penalty_var` correspondingly contributing zero CI widening).
    #        Passing the real `scores` must give exactly 0.0. ---
    M = 16
    forced_weights = np.ones(M, dtype=np.float32)          # uniform_fallback's forced weight=1.0
    real_scores_zero = np.zeros(M, dtype=np.float32)        # uniform_fallback's real (undetected) score
    res_fb = select(rng.standard_normal((M, 960)).astype(np.float32), forced_weights, k=4, seed=0)
    su_old_bug = compute_selection_uncertainty(res_fb, forced_weights)                  # old call site (bug)
    su_fixed = compute_selection_uncertainty(res_fb, forced_weights, scores=real_scores_zero)  # new call site
    assert np.isclose(su_old_bug.scan_quality_score, 1.0), \
        "sanity: reproduces the ORIGINAL bug when weights are (mis)used as the quality signal"
    assert su_fixed.scan_quality_score == 0.0, \
        f"FIX REGRESSION: uniform_fallback's real score is 0.0, must report 0.0 exactly, " \
        f"got {su_fixed.scan_quality_score} -- this fails if anyone reverts the fix"
    print(f"[7/9] regression witness OK: old call site (weights as signal) -> "
          f"{su_old_bug.scan_quality_score:.3f} (the bug); new call site (real scores) -> "
          f"{su_fixed.scan_quality_score:.3f} (fixed)")

    # --- 8. hand-computed MIXED-tier case: k-means weight forced to 1.0 for every
    #        candidate, but real scores vary (2 real sub-alpha detections + 2 padding
    #        frames at score 0) -- scan_quality_score must reflect the REAL mix, not
    #        the uniform weight ---
    hand_forced_w = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    hand_real_scores = np.array([0.12, 0.08, 0.0, 0.0], dtype=np.float32)
    hand_reps_mixed = np.array([0, 1, 2, 3], dtype=np.int64)
    sqs_mixed = scan_quality_score(hand_reps_mixed, hand_real_scores)
    assert np.isclose(sqs_mixed, (0.12 + 0.08 + 0.0 + 0.0) / 4)
    assert not np.isclose(scan_quality_score(hand_reps_mixed, hand_forced_w), sqs_mixed), \
        "weights (all 1.0) and real scores must give DIFFERENT answers for this mixed case"
    print(f"[8/9] hand-computed mixed-tier case OK: real-score sqs={sqs_mixed:.4f} "
          f"!= forced-weight sqs=1.0000")

    # --- 9. tier ordering sanity: primary (real high scores) > uniform_fallback
    #        (real scores ~0) when both report through `scores`, even though BOTH
    #        tiers could carry weights that don't reflect this at all ---
    primary_scores = rng.uniform(0.6, 0.95, size=M).astype(np.float32)
    res_primary = select(rng.standard_normal((M, 960)).astype(np.float32), primary_scores, k=4, seed=0)
    su_primary = compute_selection_uncertainty(res_primary, primary_scores, scores=primary_scores)
    assert su_primary.scan_quality_score > su_fixed.scan_quality_score, \
        "primary tier (real high scores) must score higher than uniform_fallback (real scores ~0)"
    print(f"[9/9] tier ordering OK: primary sqs={su_primary.scan_quality_score:.3f} > "
          f"uniform_fallback sqs={su_fixed.scan_quality_score:.3f}")

    print("\n[smoke] selection_uncertainty.py OK")


if __name__ == "__main__":
    _smoke_test()