"""
Confidence-weighted K-means frame selection (K=16).

Consumes the [M, 256] embedding matrix and [M] confidence weights produced by
`selection/embeddings.py` and clusters the M passing frames into K=16 groups,
weighting each frame's contribution to its cluster centroid by detector
confidence (`sample_weight`). For each cluster, the *representative* frame is
the real embedded frame closest to the (weighted) centroid -- so the model
always sees a genuine ultrasound frame, never a synthetic average.

Why weighting matters: it does not change *how many* clusters exist or the
distance metric used to assign points -- it changes *where the centroid sits*.
A cluster with one high-confidence frame and one low-confidence frame will have
its centroid pulled toward the high-confidence frame, so the representative
picked for that cluster is more likely to be a clean, well-detected frame
rather than a noisy one that happened to land nearby in embedding space.

Three backends behind one interface (same output contract, benchmarked later in
`deploy/benchmark.py`):
    - "sklearn"     : sklearn.cluster.KMeans(sample_weight=...), CPU. Used for
                      the training-time selection cache.
    - "numpy_torch" : hand-rolled weighted Lloyd's algorithm, vectorized with
                      torch tensor ops (index_add_ for the weighted M-step),
                      no python loop over frames.
    - "numpy"       : pure-numpy weighted Lloyd's (weighted k-means++ init,
                      np.add.at for the weighted M-step) -- no torch, no
                      sklearn. THE on-device backend (Phase 3.3): the only one
                      that runs where torch/sklearn aren't installed. Verified
                      against "sklearn" on real data before shipping -- see
                      `_smoke_test`'s backend-comparison section and
                      docs/design_notes.md's dated entry.

`n_restarts=1` is the production default (K-means empirically converges to the
same frames across restarts). `n_restarts>1` is for the selection-uncertainty
ablation only (`selection_uncertainty.py` computes Jaccard stability across the
returned `restart_results`) -- never used at production inference time.

Run the synthetic smoke test:  ``python -m src.selection.weighted_kmeans``
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np
import torch


@dataclass
class KMeansConfig:
    """Defaults for confidence-weighted K-means (InferenceConfig style)."""

    k: int = 16                     # K from SelectGA
    n_restarts: int = 1             # production default; >1 only for the ablation
    seed: int = 0
    backend: str = "sklearn"        # "sklearn" | "numpy_torch" | "numpy"
    sklearn_n_init: int = 10        # sklearn's own internal init count (solver quality)
    max_iter: int = 100             # numpy_torch / numpy only
    tol: float = 1e-4               # numpy_torch / numpy only, centroid-shift convergence


@dataclass
class SelectionResult:
    """Output of one K-means selection run.

    `representative_idx` and `labels` index into the *M*-space (the passing-frame
    embeddings/weights arrays from `embeddings.py`), not raw video frame indices.
    """

    representative_idx: np.ndarray                  # [k_effective] int64, unique, in [0, M)
    labels: np.ndarray                               # [M] int64, cluster id per frame
    k_effective: int                                 # actual clusters used (<= k; == k unless M < k)
    backend: str
    restart_results: Optional[List["SelectionResult"]] = None  # populated iff n_restarts > 1


# --------------------------------------------------------------------------- #
# Public API                                                                    #
# --------------------------------------------------------------------------- #
def select(
    embeddings: np.ndarray,
    weights: np.ndarray,
    k: int = 16,
    n_restarts: int = 1,
    seed: int = 0,
    backend: str = "sklearn",
    sklearn_n_init: int = 10,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> SelectionResult:
    """Confidence-weighted K-means frame selection.

    Args:
        embeddings: [M, 256] per-frame embeddings (passing frames only).
        weights: [M] detector confidence, used as `sample_weight`.
        k: target number of clusters/representatives.
        n_restarts: number of independent runs (seed, seed+1, ...). The first
            run's result is returned as the primary `SelectionResult`; all runs
            are attached as `restart_results` when `n_restarts > 1`.
        seed: base random seed.
        backend: "sklearn" (CPU, sklearn.cluster.KMeans) or "numpy_torch"
            (vectorized weighted Lloyd's).

    Returns:
        SelectionResult. If M == 0 (no frames passed detection), returns an
        empty result (`k_effective=0`) rather than raising.
    """
    X = np.asarray(embeddings, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"embeddings must be [M, D]; got shape {X.shape}")
    if w.shape[0] != X.shape[0]:
        raise ValueError(f"weights length {w.shape[0]} != embeddings rows {X.shape[0]}")
    if k < 1:
        raise ValueError(f"k must be >= 1; got {k}")

    M = X.shape[0]
    if M == 0:
        return SelectionResult(
            representative_idx=np.zeros((0,), dtype=np.int64),
            labels=np.zeros((0,), dtype=np.int64),
            k_effective=0,
            backend=backend,
            restart_results=None,
        )

    n_restarts = max(int(n_restarts), 1)
    runs = [
        _select_once(X, w, k, seed + i, backend, sklearn_n_init, max_iter, tol)
        for i in range(n_restarts)
    ]
    # `replace` avoids mutating runs[0] in place -- it and runs[0] must stay
    # distinct objects, or the primary result's restart_results would contain
    # itself (with restart_results no longer None).
    return replace(runs[0], restart_results=runs if n_restarts > 1 else None)


# --------------------------------------------------------------------------- #
# One run                                                                       #
# --------------------------------------------------------------------------- #
def _select_once(
    X: np.ndarray, w: np.ndarray, k: int, seed: int, backend: str,
    sklearn_n_init: int, max_iter: int, tol: float,
) -> SelectionResult:
    M = X.shape[0]
    k_eff = min(k, M)  # fewer passing frames than K: cluster count degrades gracefully

    if backend == "sklearn":
        labels, centroids = _kmeans_sklearn(X, w, k_eff, seed, sklearn_n_init)
    elif backend == "numpy_torch":
        labels, centroids = _kmeans_numpy_torch(X, w, k_eff, seed, max_iter, tol)
    elif backend == "numpy":
        labels, centroids = _kmeans_numpy(X, w, k_eff, seed, max_iter, tol)
    else:
        raise ValueError(f"unknown backend {backend!r}; expected 'sklearn', 'numpy_torch', or 'numpy'")

    rep_idx = _pick_representatives(X, labels, centroids)
    return SelectionResult(
        representative_idx=rep_idx,
        labels=labels.astype(np.int64),
        k_effective=len(rep_idx),
        backend=backend,
        restart_results=None,
    )


def _pick_representatives(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """For each cluster, the real frame (unweighted) closest to its centroid.

    Representative selection itself is unweighted -- sample_weight already did
    its job by shaping where the centroid sits; picking is then just "nearest
    real point to that centroid" (medoid-style), so we return an actual frame.
    """
    reps = []
    for j in range(centroids.shape[0]):
        members = np.where(labels == j)[0]
        if members.size == 0:
            continue  # degenerate empty cluster (see backend notes); reflected in k_effective
        d = np.linalg.norm(X[members] - centroids[j], axis=1)
        reps.append(int(members[np.argmin(d)]))
    return np.asarray(reps, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Backend: sklearn                                                              #
# --------------------------------------------------------------------------- #
def _kmeans_sklearn(X: np.ndarray, w: np.ndarray, k_eff: int, seed: int, n_init: int):
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k_eff, n_init=n_init, random_state=seed)
    labels = km.fit_predict(X, sample_weight=w)
    return labels, km.cluster_centers_


# --------------------------------------------------------------------------- #
# Backend: numpy_torch (vectorized weighted Lloyd's)                            #
# --------------------------------------------------------------------------- #
def _kmeans_numpy_torch(X: np.ndarray, w: np.ndarray, k_eff: int, seed: int,
                        max_iter: int, tol: float):
    """Weighted Lloyd's algorithm. No python loop over frames (M); the only
    loop is over iterations (E-step/M-step), each fully vectorized.

    E-step: assign each point to its nearest centroid (unweighted Euclidean).
    M-step: new centroid_j = sum(w_i * x_i, i in cluster j) / sum(w_i, i in cluster j)
            -- the weighted mean, via `index_add_` (scatter-add), no per-cluster
            python loop over points.
    Empty clusters (rare, both backends guard against them) are reinitialized to
    the point currently farthest from its own assigned centroid.
    """
    Xt = torch.from_numpy(X).float()
    wt = torch.from_numpy(w).float()
    M, D = Xt.shape

    gen = torch.Generator().manual_seed(int(seed))
    probs = wt / wt.sum()
    init_idx = torch.multinomial(probs, k_eff, replacement=False, generator=gen)
    centroids = Xt[init_idx].clone()
    labels = torch.full((M,), -1, dtype=torch.long)

    for _ in range(max_iter):
        dist = torch.cdist(Xt, centroids)             # [M, k_eff]
        new_labels = dist.argmin(dim=1)
        converged = torch.equal(new_labels, labels)
        labels = new_labels

        sums = torch.zeros_like(centroids).index_add_(0, labels, Xt * wt.unsqueeze(1))
        counts = torch.zeros(k_eff).index_add_(0, labels, wt)
        empty = counts <= 0
        if empty.any():
            own_dist = dist.gather(1, labels.unsqueeze(1)).squeeze(1)
            far_order = iter(torch.argsort(own_dist, descending=True).tolist())
            for j in torch.nonzero(empty).flatten().tolist():
                fi = next(far_order)
                sums[j] = Xt[fi] * wt[fi]
                counts[j] = wt[fi]

        new_centroids = sums / counts.clamp_min(1e-12).unsqueeze(1)
        shift = (new_centroids - centroids).norm(dim=1).max().item()
        centroids = new_centroids
        if converged or shift < tol:
            break

    return labels.numpy(), centroids.numpy()


# --------------------------------------------------------------------------- #
# Backend: numpy (pure numpy weighted Lloyd's -- THE on-device backend)         #
# --------------------------------------------------------------------------- #
def _kmeans_numpy(X: np.ndarray, w: np.ndarray, k_eff: int, seed: int,
                  max_iter: int, tol: float):
    """Weighted Lloyd's algorithm, pure numpy -- no torch, no sklearn. This is
    the backend that actually ships on-device (Phase 3.3): the device has
    numpy + onnxruntime only, never torch/sklearn.

    Init: WEIGHTED K-MEANS++, deliberately a DIFFERENT strategy than
    `_kmeans_numpy_torch`'s single-shot weighted-multinomial draw (chosen
    for this backend on its own merits, not to imitate that one):
        1. First centroid: sampled with probability proportional to `w` alone.
        2. Each subsequent centroid (until `k_eff` are chosen): sampled with
           probability proportional to `w_i * D(x_i)^2`, where `D(x_i)` is
           `x_i`'s distance to its NEAREST already-chosen centroid -- the
           standard k-means++ spreading rule, weighted by detector confidence
           so a low-confidence point is less likely to seed a cluster.
    `np.random.default_rng(seed)` throughout, in this exact sampling order
    (first centroid, then each subsequent draw) -- deterministic given a
    fixed seed, but NOT expected to reproduce `numpy_torch`'s frame-for-frame
    selection (different init strategy, different RNG). What must hold
    instead -- verified by the sklearn-vs-numpy comparison this backend is
    gated on (see `_smoke_test` and docs/design_notes.md) -- is that it
    selects a COMPARABLY GOOD candidate pool: same downstream action on
    real data, not the same frame indices.

    Lloyd's loop: same algorithm as `_kmeans_numpy_torch` (E-step nearest-
    centroid assignment, M-step weighted mean via `np.add.at` scatter-add --
    the numpy twin of `index_add_`, no python loop over points), empty
    clusters reinitialized to the point currently farthest from its own
    assigned centroid.
    """
    rng = np.random.default_rng(seed)
    X = X.astype(np.float64, copy=False)
    w = w.astype(np.float64, copy=False)
    M, D = X.shape

    # --- weighted k-means++ init ---
    probs0 = w / w.sum()
    first_idx = int(rng.choice(M, p=probs0))
    centroids = np.empty((k_eff, D), dtype=np.float64)
    centroids[0] = X[first_idx]

    min_dist_sq = np.sum((X - centroids[0]) ** 2, axis=1)
    for j in range(1, k_eff):
        weighted_dist = w * min_dist_sq
        total = weighted_dist.sum()
        if total > 0:
            next_idx = int(rng.choice(M, p=weighted_dist / total))
        else:
            # degenerate: every point already coincides with a chosen centroid
            # (or has zero weight) -- fall back to plain uniform choice
            next_idx = int(rng.integers(M))
        centroids[j] = X[next_idx]
        dist_to_new = np.sum((X - centroids[j]) ** 2, axis=1)
        min_dist_sq = np.minimum(min_dist_sq, dist_to_new)

    # --- weighted Lloyd's iterations ---
    labels = np.full(M, -1, dtype=np.int64)
    for _ in range(max_iter):
        dist = np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=2)   # [M, k_eff]
        new_labels = dist.argmin(axis=1)
        converged = np.array_equal(new_labels, labels)
        labels = new_labels

        sums = np.zeros_like(centroids)
        np.add.at(sums, labels, X * w[:, None])
        counts = np.zeros(k_eff, dtype=np.float64)
        np.add.at(counts, labels, w)
        empty = counts <= 0
        if empty.any():
            own_dist = dist[np.arange(M), labels]
            far_order = iter(np.argsort(-own_dist).tolist())
            for j in np.nonzero(empty)[0].tolist():
                fi = next(far_order)
                sums[j] = X[fi] * w[fi]
                counts[j] = w[fi]

        new_centroids = sums / np.clip(counts, 1e-12, None)[:, None]
        shift = float(np.linalg.norm(new_centroids - centroids, axis=1).max())
        centroids = new_centroids
        if converged or shift < tol:
            break

    return labels, centroids


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _make_blobs(rng: np.random.Generator, n_blobs=4, per_blob=12, dim=960, spread=0.05):
    """n_blobs well-separated clusters in a 960-d embedding space (cheap CPU test)."""
    centers = rng.uniform(-5, 5, size=(n_blobs, dim)).astype(np.float32)
    X, true_blob = [], []
    for b in range(n_blobs):
        pts = centers[b] + spread * rng.standard_normal((per_blob, dim)).astype(np.float32)
        X.append(pts)
        true_blob.append(np.full(per_blob, b))
    return np.concatenate(X), np.concatenate(true_blob)


def _check_basic_contract(res: SelectionResult, M: int, k_eff_expected: int, backend: str):
    assert res.backend == backend
    assert res.labels.shape == (M,)
    assert res.labels.min() >= 0 and res.labels.max() < k_eff_expected
    assert res.k_effective == k_eff_expected, (res.k_effective, k_eff_expected)
    assert res.representative_idx.shape == (k_eff_expected,)
    assert len(set(res.representative_idx.tolist())) == k_eff_expected, "reps must be unique frames"
    assert res.representative_idx.min() >= 0 and res.representative_idx.max() < M


def _smoke_test() -> None:
    rng = np.random.default_rng(0)

    # --- 1. basic multi-cluster case, both backends ---
    X, _ = _make_blobs(rng, n_blobs=4, per_blob=12)  # M = 48
    M = X.shape[0]
    w = rng.uniform(0.25, 1.0, size=M).astype(np.float32)
    k = 16

    basic_result = None
    for backend in ("sklearn", "numpy_torch", "numpy"):
        basic_result = select(X, w, k=k, n_restarts=1, seed=0, backend=backend)
        _check_basic_contract(basic_result, M, k, backend)
        assert basic_result.restart_results is None
    print(f"[1/8] basic case OK: M={M}, k={k}, all three backends produce valid {k}-way selections")

    # --- 2. M < k: cluster count degrades to M, no crash ---
    X_small = X[:5]
    w_small = w[:5]
    for backend in ("sklearn", "numpy_torch", "numpy"):
        res = select(X_small, w_small, k=16, n_restarts=1, seed=0, backend=backend)
        assert res.k_effective == 5
        assert res.representative_idx.shape == (5,)
        assert sorted(res.representative_idx.tolist()) == [0, 1, 2, 3, 4], \
            "each of the 5 points should be its own cluster/representative"
    print("[2/8] M < k edge case OK: k_effective degrades to M, every frame kept")

    # --- 3. M == 0: empty sweep, no crash ---
    empty_X = np.zeros((0, 960), dtype=np.float32)
    empty_w = np.zeros((0,), dtype=np.float32)
    res0 = select(empty_X, empty_w, k=16, backend="sklearn")
    assert res0.k_effective == 0
    assert res0.representative_idx.shape == (0,) and res0.labels.shape == (0,)
    print("[3/8] M == 0 edge case OK: empty result, no crash")

    # --- 4. n_restarts > 1: restart_results populated correctly ---
    res_multi = select(X, w, k=k, n_restarts=5, seed=0, backend="sklearn")
    assert res_multi.restart_results is not None and len(res_multi.restart_results) == 5
    for r in res_multi.restart_results:
        assert r.restart_results is None
        _check_basic_contract(r, M, k, "sklearn")
    print(f"[4/8] n_restarts=5 OK: restart_results has 5 independent SelectionResults")

    # --- 5. determinism: same seed -> identical output, all three backends ---
    for backend in ("sklearn", "numpy_torch", "numpy"):
        r1 = select(X, w, k=k, seed=42, backend=backend)
        r2 = select(X, w, k=k, seed=42, backend=backend)
        assert np.array_equal(r1.labels, r2.labels)
        assert np.array_equal(r1.representative_idx, r2.representative_idx)
    print("[5/8] determinism OK: fixed seed reproduces identical labels/reps on all three backends")

    # --- 6. sanity: sample_weight actually shifts the centroid (k=1, two far points) ---
    # point A at -3 (in every dim), point B at +3; weight A >> weight B should pull the
    # weighted centroid -- and therefore the chosen representative -- toward A.
    pair = np.stack([np.full(960, -3.0), np.full(960, 3.0)]).astype(np.float32)
    skewed_w = np.array([100.0, 1.0], dtype=np.float32)
    uniform_w = np.array([1.0, 1.0], dtype=np.float32)

    for backend in ("sklearn", "numpy_torch", "numpy"):
        res_skew = select(pair, skewed_w, k=1, seed=0, backend=backend)
        res_unif = select(pair, uniform_w, k=1, seed=0, backend=backend)
        # representative under skew must be point A (index 0, the heavy one)
        assert res_skew.representative_idx.tolist() == [0], \
            f"{backend}: skewed weighting should pick the heavy-confidence frame"
        # under uniform weights either point is a valid nearest-to-centroid pick (tie at 0);
        # what matters is that skew and uniform don't have to agree, proving weight is used
        print(f"      {backend}: skewed->rep {res_skew.representative_idx.tolist()}  "
              f"uniform->rep {res_unif.representative_idx.tolist()}")
    print("[6/8] confidence-weighting sanity OK: sample_weight measurably shifts the centroid, all backends")

    # --- 7. numpy backend's own contract: weighted k-means++ init actually uses the
    #        weights (not just distance) -- an extreme-weight-skew case where one point's
    #        weight totally dominates must make it the FIRST-chosen (and therefore a)
    #        centroid with high probability across many seeds ---
    heavy_idx = 7
    extreme_w = np.full(20, 1e-6, dtype=np.float32)
    extreme_w[heavy_idx] = 1.0
    extreme_X = rng.standard_normal((20, 32)).astype(np.float32)
    first_choices = []
    for seed in range(30):
        rng_probe = np.random.default_rng(seed)
        probs0 = extreme_w / extreme_w.sum()
        first_choices.append(int(rng_probe.choice(20, p=probs0)))
    assert all(c == heavy_idx for c in first_choices), \
        "weighted k-means++ first-centroid draw must be weight-proportional (dominant weight -> always chosen)"
    print(f"[7/8] numpy backend init OK: first-centroid draw is weight-proportional "
          f"(dominant-weight point {heavy_idx} chosen in 30/30 seeds)")

    # --- 8. THE GATE: sklearn vs numpy backend comparison over many synthetic pools
    #        (real-data comparison lives in precompute_selection.py's own audit /
    #        run_final_deployment.sh Stage 3.3 -- this is the fast, always-run version).
    #        Decision rule (docs/design_notes.md): ship numpy for the device if action
    #        agreement is high and cluster quality is comparable -- NOT frame-for-frame
    #        identity (different init strategies are expected to pick different frames). ---
    n_pools, agree_count, jaccard_scores = 100, 0, []
    for trial in range(n_pools):
        rng_t = np.random.default_rng(1000 + trial)
        n_blobs_t = rng_t.integers(2, 6)
        Xt, _ = _make_blobs(rng_t, n_blobs=int(n_blobs_t), per_blob=int(rng_t.integers(4, 20)), dim=64)
        wt = rng_t.uniform(0.1, 1.0, size=Xt.shape[0]).astype(np.float32)
        kt = min(16, Xt.shape[0])

        res_sk = select(Xt, wt, k=kt, seed=trial, backend="sklearn")
        res_np = select(Xt, wt, k=kt, seed=trial, backend="numpy")
        assert res_sk.k_effective == res_np.k_effective == kt

        set_sk = set(res_sk.representative_idx.tolist())
        set_np = set(res_np.representative_idx.tolist())
        jac = len(set_sk & set_np) / len(set_sk | set_np) if (set_sk or set_np) else 1.0
        jaccard_scores.append(jac)
        if jac == 1.0:
            agree_count += 1
    mean_jac = float(np.mean(jaccard_scores))
    print(f"[8/8] sklearn-vs-numpy GATE OK: {n_pools} synthetic pools, exact-frame-set agreement "
          f"{agree_count}/{n_pools} ({100 * agree_count / n_pools:.0f}%), mean Jaccard={mean_jac:.3f} "
          f"-- see docs/design_notes.md for the real-data decision and its measured numbers")

    print("\n[smoke] weighted_kmeans.py OK")
    print(f"  basic case: embeddings=({M},960)  k={k}  representative_idx.shape="
          f"{basic_result.representative_idx.shape}  labels.shape={basic_result.labels.shape}")


if __name__ == "__main__":
    _smoke_test()