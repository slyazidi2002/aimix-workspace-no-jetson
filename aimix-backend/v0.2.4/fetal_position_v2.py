"""fetal_position_v0.2 -- reference implementation of the v2 classifier (numpy only).

Input: the MobileFetalCLIP frame embeddings of ONE visit, sweep by sweep, as produced by the v0.1 ONNX path
(Deploy_ONNX/pipeline/onnx_embedding.py: every frame of the mp4, in frame order, plus its black-frame flag).
Output: P(non-cephalic); `prediction` (non-cephalic if score >= threshold, the sensitivity-oriented operating point);
`level` (non-cephalic >= threshold_non_cephalic > check presentation >= threshold > cephalic); which path scored it.

Sweeps must be passed in protocol order: V1 .. VK (vertical, swept base -> fundus, lines mother's right -> left),
then H1 .. HK (horizontal, swept mother's right -> left, lines low -> high). K = 5 (10 sweeps, SFH >= 25 cm) or
K = 3 (6 sweeps, SFH 16-24 cm). If a sweep was repeated, pass the last recording.

Two paths, chosen by the number of sweeps:
  10 sweeps -> "5x5": segment5 + spinemap_headspine (late fusion)
   6 sweeps -> "3x3": pa_emb5 + pa_map5 (late fusion), trained on 10- and 6-sweep visits
Each part was trained as StandardScaler -> PCA -> logistic regression; that chain is linear, so it ships as one weight
vector per part: part log-odds = x . w + b. The visit score is sigmoid(mean of the parts' log-odds).

Features (identical to the training code in Development/v2):
  pos      = frame_index / (n_frames - 1), n_frames counting black frames; black frames are then dropped;
             embeddings are L2-normalised.
  segment5 = per sweep, mean embedding in 5 equal position segments (empty segment -> sweep mean); 10 x 5 x d.
  spinemap_headspine = per frame softmax(logit_scale * e . T) over 5 text classes (brain, abdomen, heart, femur,
             spine); P(head = brain) and P(spine) averaged in 10 equal position bins per sweep (empty -> sweep mean);
             layout (2 classes, 10 sweeps, 10 bins).
  pa_emb5 / pa_map5 = every frame placed on a 5 x 5 uterus grid (V line i at lateral i/(K-1), height = pos;
             H line j at height j/(K-1), lateral = pos); mean embedding / mean (P(head), P(spine)) per cell; empty
             cells (3x3: 4 interior cells) = mean of the filled 4-neighbours, else the visit mean. Layout (row = height
             cell, column = lateral cell, value).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent


class VisitError(ValueError):
    """The visit cannot be scored (wrong number of sweeps, too few usable frames)."""


def _softmax_head_spine(emb: np.ndarray, text: np.ndarray, scale: float, keep: list[int]) -> np.ndarray:
    lg = scale * emb @ text.T
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return p[:, keep]


def _bin_means(vals: np.ndarray, bins: np.ndarray, n: int) -> np.ndarray:
    """Mean of vals per bin 0..n-1; empty bin -> mean over all vals."""
    out = np.empty((n, vals.shape[1]), dtype=np.float64)
    for b in range(n):
        m = bins == b
        out[b] = vals[m].mean(0) if m.any() else vals.mean(0)
    return out


def _grid_fill(vals: np.ndarray, cx: np.ndarray, cy: np.ndarray, g: int) -> np.ndarray:
    out = np.zeros((g, g, vals.shape[1]), dtype=np.float64)
    n = np.zeros((g, g))
    np.add.at(out, (cy, cx), vals)
    np.add.at(n, (cy, cx), 1)
    filled = n > 0
    out[filled] /= n[filled][:, None]
    for y in range(g):
        for x in range(g):
            if not filled[y, x]:
                nb = [out[yy, xx] for yy, xx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1))
                      if 0 <= yy < g and 0 <= xx < g and filled[yy, xx]]
                out[y, x] = np.mean(nb, 0) if nb else vals.mean(0)
    return out.reshape(-1)


class FetalPositionV2:
    def __init__(self, model_dir: Path = HERE / "model"):
        model_dir = Path(model_dir)
        self.cfg = json.loads((model_dir / "config.json").read_text())
        t = np.load(model_dir / "text_embeddings.npz")
        self.text, self.logit_scale = t["T"].astype(np.float32), float(t["logit_scale"])
        self.keep = [list(t["classes"]).index(c) for c in self.cfg["map_classes"]]
        self.parts = {name: dict(np.load(model_dir / f"{name}.npz")) for p in self.cfg["paths"].values() for name in p["parts"]}

    # ---------------- features ----------------
    def _prepare(self, sweeps: list[dict]) -> tuple[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
        path = {10: "5x5", 6: "3x3"}.get(len(sweeps))
        if path is None:
            raise VisitError(f"{len(sweeps)} sweeps; v0.2 accepts 10 (5x5) or 6 (3x3)")
        out = []
        for i, s in enumerate(sweeps):
            e = np.asarray(s["embeddings"], dtype=np.float32)
            black = np.asarray(s["is_black"], dtype=bool)
            if len(e) != len(black):
                raise VisitError(f"sweep {i}: {len(e)} embeddings but {len(black)} black flags")
            # Position along the sweep (0..1): given by the caller when frames were sampled (original positions),
            # otherwise from the frame order, as before
            pos = (np.asarray(s["pos"], dtype=np.float64) if s.get("pos") is not None
                   else np.arange(len(e)) / max(len(e) - 1, 1))
            if len(pos) != len(e):
                raise VisitError(f"sweep {i}: {len(e)} embeddings but {len(pos)} positions")
            e, pos = e[~black], pos[~black]
            if len(e) < self.cfg["min_frames_per_sweep"]:
                raise VisitError(f"sweep {i}: {len(e)} non-black frames (< {self.cfg['min_frames_per_sweep']})")
            e = e / np.linalg.norm(e, axis=1, keepdims=True)
            out.append((e, pos, _softmax_head_spine(e, self.text, self.logit_scale, self.keep)))
        return path, out

    def features(self, sweeps: list[dict]) -> tuple[str, dict[str, np.ndarray]]:
        path, sw = self._prepare(sweeps)
        if path == "5x5":
            ns, nb = self.cfg["segments"], self.cfg["map_bins"]
            seg = np.stack([_bin_means(e, np.minimum((pos * ns).astype(int), ns - 1), ns) for e, pos, _ in sw])
            maps = np.stack([_bin_means(p, np.minimum((pos * nb).astype(int), nb - 1), nb) for _, pos, p in sw])
            return path, {"segment5": seg.astype(np.float32).reshape(-1),
                          "spinemap_headspine": maps.transpose(2, 0, 1).astype(np.float32).reshape(-1)}
        g, k = self.cfg["grid"], len(sw) // 2
        cx, cy = [], []
        for rank, (_, pos, _) in enumerate(sw):
            lateral = np.full(len(pos), rank / (k - 1)) if rank < k else pos
            height = pos if rank < k else np.full(len(pos), (rank - k) / (k - 1))
            cx.append(np.minimum((lateral * g).astype(int), g - 1))
            cy.append(np.minimum((height * g).astype(int), g - 1))
        cx, cy = np.concatenate(cx), np.concatenate(cy)
        e = np.concatenate([s[0] for s in sw])
        p = np.concatenate([s[2] for s in sw])
        return path, {"pa_emb5": _grid_fill(e, cx, cy, g).astype(np.float32),
                      "pa_map5": _grid_fill(p, cx, cy, g).astype(np.float32)}

    # ---------------- scoring ----------------
    def part_logit(self, name: str, x: np.ndarray) -> float:
        m = self.parts[name]
        return float(np.asarray(x, dtype=np.float64) @ m["w"] + m["b"])

    def predict(self, sweeps: list[dict]) -> dict:
        path, feats = self.features(sweeps)
        logits = {n: self.part_logit(n, feats[n]) for n in self.cfg["paths"][path]["parts"]}
        score = float(1 / (1 + np.exp(-np.mean(list(logits.values())))))
        cfg = self.cfg["paths"][path]
        thr, high = cfg["threshold"], cfg.get("threshold_non_cephalic", cfg["threshold"])
        level = "non-cephalic" if score >= high else "check presentation" if score >= thr else "cephalic"
        return {"model_version": self.cfg["model_version"], "path": path, "p_non_cephalic": score, "threshold": thr,
                "threshold_non_cephalic": high, "prediction": "non-cephalic" if score >= thr else "cephalic",
                "level": level, "part_logits": logits}
