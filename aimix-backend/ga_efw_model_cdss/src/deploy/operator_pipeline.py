"""
src/deploy/operator_pipeline.py

Two halves in one file, kept together deliberately (see the note at the
bottom of this docstring for why they aren't split):

  1. THE PORTABLE, ON-DEVICE HALF (`GrowthReferenceGrid`, `classify_growth_portable`,
     `mc_propagate_portable`, `action_reasons_portable`, `build_operator_card`) --
     dependency-light (numpy ONLY -- no pandas, scipy, or torch) reference
     implementation of the growth-classification + REFER/CONTINUE_CARE
     action-policy pipeline that otherwise runs only on the host
     (`growth/classify.py` + `growth/mc_propagation.py` +
     `growth/reference_tables.py` + `inference/subject_prediction.py`, which
     pull in pandas + scipy for CSV loading and the inverse-normal CDF).

     WHY THIS HALF EXISTS: the exported neural net (`export.py`'s
     `PerFrameHead`/`WAASweepHead`) only produces (mu_ga, var_ga, mu_efw,
     var_efw) -- it does NOT classify growth or decide CONTINUE_CARE vs
     REFER. That decision has to run somewhere the operator actually sees it:
         - Jetson Nano: full Python is available, so this half runs AS-IS.
         - Android phone: no Python runtime for the app itself, so this half
           is the exact, cross-checked SPEC to port to Kotlin -- every
           function is plain arithmetic (linear interpolation, comparisons,
           repeated normal sampling), chosen so a line-by-line port needs no
           numerical library on the Kotlin side either.

     Inputs are the exported model's raw output (mu_ga, var_ga, mu_efw,
     var_efw in real units: days, grams) plus two JSON files the export half
     below writes alongside the model export:
         - `<model>_<curve>_growth_reference_<version>.json`: the percentile
           grid (list of {"ga_days": ..., "p3": ..., "p5": ..., ...}), loaded
           via `GrowthReferenceGrid.from_json`.
         - `<model>_operator_config_<version>.json`: every threshold/constant
           this half needs (SGA/LGA percentiles, LBW/macrosomia grams, the
           borderline MC probability, GA display-band cutoffs, T_GA/T_EFW, MC
           sample count/seed) -- a plain dict, no schema magic needed on
           either the Python or Kotlin side.

  2. THE HOST EXPORT HALF (`export_operator_bundle`, CLI) -- writes those two
     JSON files, reading the REAL growth reference table via
     `growth/reference_tables.py` (pandas/scipy) so the exported grid is
     byte-for-byte the same numbers the host pipeline itself uses, not a
     second, independently-typed copy that could silently drift. Its
     pandas/scipy/growth-module imports are all LAZY (inside the function,
     not at module top) -- same convention as `export.py`'s coremltools/onnx
     imports -- so copying just the portable half's functions to a device
     still works even where pandas/scipy were never installed.

Kept in ONE file rather than two: they're always used together (you export
the bundle, then run the portable half against it), and neither half is
useful in isolation -- splitting them added an import-wiring seam without
reducing what either side needs to know about the other. The half-1/half-2
boundary is enforced by import discipline (module-top imports for half 1 stay
numpy-only) rather than a file boundary.

Correctness is enforced by `_smoke_test()`'s cross-check: it runs the REAL
host pipeline (`growth/classify.py` + `growth/mc_propagation.py` +
`inference/subject_prediction.py`) and this file's portable half on IDENTICAL
inputs and asserts the operator cards match field-for-field -- a mismatch
means the portable spec has drifted from the pipeline it's supposed to mirror.

Run the synthetic smoke test:  ``python -m src.deploy.operator_pipeline``
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_CI_Z = 1.96   # ~95% interval multiplier -- must match inference/subject_prediction.py's _CI_Z


# --------------------------------------------------------------------------- #
# Growth reference grid: numpy twin of growth/reference_tables.py::GrowthReferenceTable #
# --------------------------------------------------------------------------- #
@dataclass
class GrowthReferenceGrid:
    """Percentile-grid growth reference, loaded from the portable JSON
    the export half below writes (rather than the pandas CSV `reference_tables.py`
    reads on the host). Same interpolation algorithm as
    `growth/reference_tables.py::GrowthReferenceTable` -- see that module's
    docstring for why a percentile grid (not fitted L/M/S) is the right
    representation for INTERGROWTH-21st's published EFW standard."""
    ga_days: np.ndarray
    percentile_list: List[float]
    percentile_values: Dict[float, np.ndarray]

    @classmethod
    def from_json(cls, path: str) -> "GrowthReferenceGrid":
        with open(path) as f:
            rows = json.load(f)
        if not rows:
            raise ValueError(f"{path}: growth reference grid is empty")
        ga_days = np.array([r["ga_days"] for r in rows], dtype=np.float64)
        pct_keys = sorted((k for k in rows[0] if k != "ga_days"), key=lambda k: float(k[1:]))
        percentile_list = [float(k[1:]) for k in pct_keys]
        percentile_values = {
            float(k[1:]): np.array([r[k] for r in rows], dtype=np.float64) for k in pct_keys
        }
        return cls(ga_days=ga_days, percentile_list=percentile_list, percentile_values=percentile_values)

    def _interp_row(self, ga_days: float) -> Tuple[np.ndarray, bool]:
        lo, hi = float(self.ga_days.min()), float(self.ga_days.max())
        out_of_range = ga_days < lo or ga_days > hi
        g = min(max(ga_days, lo), hi)
        row = np.array([np.interp(g, self.ga_days, self.percentile_values[p]) for p in self.percentile_list])
        return row, out_of_range

    def percentile_for_value(self, ga_days: float, efw_grams: float) -> Tuple[float, bool]:
        """EFW -> percentile rank (0-100). Extrapolates past the outermost
        published percentile using the local slope (not clamped to 3/97) --
        same convention as `reference_tables.py::percentile_for_value`."""
        row, out_of_range = self._interp_row(ga_days)
        pcts = np.array(self.percentile_list, dtype=np.float64)
        if efw_grams <= row[0]:
            slope = (pcts[1] - pcts[0]) / (row[1] - row[0])
            pct = pcts[0] + slope * (efw_grams - row[0])
        elif efw_grams >= row[-1]:
            slope = (pcts[-1] - pcts[-2]) / (row[-1] - row[-2])
            pct = pcts[-1] + slope * (efw_grams - row[-1])
        else:
            pct = float(np.interp(efw_grams, row, pcts))
        return float(np.clip(pct, 0.01, 99.99)), out_of_range


# --------------------------------------------------------------------------- #
# Classification + MC propagation: numpy twins of growth/classify.py + growth/mc_propagation.py #
# --------------------------------------------------------------------------- #
def classify_growth_portable(ga_days: float, efw_grams: float, grid: GrowthReferenceGrid, config: dict) -> dict:
    """Numpy twin of `growth/classify.py::classify_growth`. Returns a plain
    dict (not a dataclass) so a Kotlin port has one obvious shape to match.

    TERM-GATING (mirrors classify_growth's `TERM_GA_DAYS`, supersedes O1):
    `lbw`/`macrosomia` only fire when `ga_days >= config["term_ga_days"]`
    (259d/37wk) -- see `growth/classify.py`'s module docstring for the full
    rationale and the measured pre-term false-positive rate this fixes."""
    pct, out_of_range = grid.percentile_for_value(ga_days, efw_grams)
    if pct < config["sga_threshold_pct"]:
        category = "SGA"
    elif pct > config["lga_threshold_pct"]:
        category = "LGA"
    else:
        category = "AGA"
    is_term = ga_days >= config["term_ga_days"]
    return {
        "percentile": pct, "category": category,
        "severe_sga": pct < config["severe_sga_threshold_pct"],
        "lbw": is_term and efw_grams < config["lbw_threshold_g"],
        "macrosomia": is_term and efw_grams > config["macrosomia_threshold_g"],
        "out_of_range": out_of_range,
    }


def mc_propagate_portable(
    ga_mu: float, ga_sigma: float, efw_mu: float, efw_sigma: float,
    grid: GrowthReferenceGrid, config: dict,
) -> dict:
    """Numpy twin of `growth/mc_propagation.py::mc_propagate`. Same sampling
    order (GA then EFW, both via `rng.normal`) and the same
    `np.random.default_rng(seed)` PCG64 algorithm as the host version, so
    given the same (mu, sigma, n_samples, seed) this produces BIT-IDENTICAL
    samples -- not just a statistically-similar approximation. That identity
    is what this module's own cross-check smoke test verifies."""
    n_samples, seed = config["mc_n_samples"], config["mc_seed"]
    rng = np.random.default_rng(seed)
    ga_samples = np.clip(rng.normal(ga_mu, ga_sigma, size=n_samples), 1.0, None)
    efw_samples = np.clip(rng.normal(efw_mu, efw_sigma, size=n_samples), 1.0, None)

    percentiles = np.array([grid.percentile_for_value(g, e)[0] for g, e in zip(ga_samples, efw_samples)])
    is_sga = percentiles < config["sga_threshold_pct"]
    is_lga = percentiles > config["lga_threshold_pct"]
    is_aga = ~is_sga & ~is_lga
    return {
        "p_sga": float(is_sga.mean()), "p_aga": float(is_aga.mean()), "p_lga": float(is_lga.mean()),
        "mean_percentile": float(percentiles.mean()),
    }


# --------------------------------------------------------------------------- #
# Action policy: numpy/plain-python twin of inference/subject_prediction.py's gate #
# --------------------------------------------------------------------------- #
def confidence_band_portable(value: float, config: dict) -> str:
    if value <= config["ga_band_high_max_days"]:
        return "HIGH"
    elif value <= config["ga_band_medium_max_days"]:
        return "MEDIUM"
    return "LOW"


def action_reasons_portable(
    ga_sigma: float, efw_sigma: float, growth_category: str, severe_sga: bool,
    lbw: bool, macrosomia: bool, p_sga: float, p_lga: float, config: dict,
) -> Tuple[str, ...]:
    """Numpy/plain-python twin of `inference/subject_prediction.py::_action_reasons`.
    Same reason-code strings, same trigger order, same "never empty" contract."""
    reasons: List[str] = []
    if ga_sigma > config["t_ga_days"]:
        reasons.append("high_uncertainty_ga")
    if efw_sigma > config["t_efw_grams"]:
        reasons.append("high_uncertainty_efw")

    if growth_category == "SGA":
        reasons.append("abnormal_finding_sga_confident_severe" if severe_sga else "abnormal_finding_sga_confident")
    elif p_sga >= config["borderline_mc_prob"]:
        reasons.append("abnormal_finding_sga_borderline")

    if growth_category == "LGA":
        reasons.append("abnormal_finding_lga_confident")
    elif p_lga >= config["borderline_mc_prob"]:
        reasons.append("abnormal_finding_lga_borderline")

    if lbw:
        reasons.append("abnormal_finding_lbw")
    if macrosomia:
        reasons.append("abnormal_finding_macrosomia")

    if not reasons:
        reasons.append("reliable_normal_range")
    return tuple(reasons)


# --------------------------------------------------------------------------- #
# Multi-sweep aggregation: numpy twin of inference/aggregate.py                 #
# --------------------------------------------------------------------------- #
@dataclass
class PortableSweep:
    """One sweep's ALREADY-POOLED (frame -> sweep) prediction for BOTH tasks --
    numpy/on-device twin of `aggregate.py::SweepPrediction`, but holding GA and
    EFW together in one object (one `PortableSweep` per physical sweep the
    device processed -- exactly what one forward pass of the exported net
    produces: (mu_ga, var_ga, mu_efw, var_efw) for that sweep).

    `within_var_ga`/`within_var_efw` is the K-means-restart variance (see
    `selection_uncertainty.py`) -- `None` in fast mode (`n_restarts=1`, the
    on-device default), matching `SweepPrediction.within_sweep_var`'s "0 when
    n_restarts=1" contract exactly. `scan_quality_score` is the OTHER
    frame-selection signal that exists even at n_restarts=1 -- see
    `aggregate_sweeps_portable`'s docstring for how it feeds `within_var`.
    `selection_tier` ("primary"/"recovered"/"uniform_fallback") is carried
    for diagnostics/logging only; it does not feed the arithmetic here."""
    mu_ga: float
    var_ga: float
    mu_efw: float
    var_efw: float
    scan_quality_score: Optional[float] = None
    within_var_ga: Optional[float] = None
    within_var_efw: Optional[float] = None
    selection_tier: Optional[str] = None

    def __post_init__(self):
        if self.var_ga < 0 or self.var_efw < 0:
            raise ValueError(f"var_ga/var_efw must be non-negative; got {self.var_ga}, {self.var_efw}")
        if self.within_var_ga is not None and self.within_var_ga < 0:
            raise ValueError(f"within_var_ga must be non-negative; got {self.within_var_ga}")
        if self.within_var_efw is not None and self.within_var_efw < 0:
            raise ValueError(f"within_var_efw must be non-negative; got {self.within_var_efw}")
        if self.scan_quality_score is not None and not (0.0 <= self.scan_quality_score <= 1.0):
            raise ValueError(f"scan_quality_score must be in [0,1]; got {self.scan_quality_score}")


def aggregate_sweeps_portable(sweeps: Sequence[PortableSweep], task: str, config: dict) -> dict:
    """Numpy twin of `aggregate.py::aggregate_sweeps_to_subject`, for ONE task
    (`task` in {"ga", "efw"}) across a subject's sweeps.

    THIS IS THE DEFECT 1.3 FIX: the pre-fix device path pooled a subject's
    sweeps with plain inverse-variance pooling over (mu_s, var_s) alone --
    mathematically identical to `SubjectAggregate` with `within_var=0` and
    `between_var=0` forced, i.e. ALEATORIC ONLY. That silently drops the
    between-sweep disagreement term (`var_s(mu_s)`, 19-31% of total sigma on
    real data) and the frame-selection within-sweep term, so the reported
    sigma is systematically too small and the REFER gate under-fires. This
    function reproduces the SAME three-way decomposition
    (aleatoric + within + between) the host's `aggregate_sweeps_to_subject`
    computes, just in numpy so it runs on-device.

    `within_var`'s per-sweep contribution is `max(restart_var, quality_penalty)`
    exactly like the host: `quality_penalty = fs_penalty_var_<task> * (1 -
    scan_quality_score) ** fs_penalty_power`, read from `config` (both
    `None`/absent -> penalty is 0.0, i.e. no fabricated calibration -- same
    "never fabricate" stance as `t_ga = inf`). A sweep contributes to the
    `within_var` mean only if it carries AT LEAST ONE of the two signals,
    same as the host (see that function's docstring for why).
    """
    if task not in ("ga", "efw"):
        raise ValueError(f"task must be 'ga' or 'efw'; got {task!r}")
    if not sweeps:
        raise ValueError("aggregate_sweeps_portable requires at least 1 sweep")

    mus = np.array([getattr(s, f"mu_{task}") for s in sweeps], dtype=np.float64)
    vars_ = np.array([getattr(s, f"var_{task}") for s in sweeps], dtype=np.float64)

    # precision-weighted (inverse-variance) pool -- numpy twin of
    # models/aggregation.py::inverse_variance_pool, matching its EXACT formula
    # (eps=1e-8 added to both the per-term precision AND the outer denominator,
    # not just clipped) -- for EFW-scale variances (thousands of grams^2),
    # precision terms are themselves ~1e-4, so eps on the denominator is NOT
    # negligible there; a plain np.clip-based pool measurably diverges from
    # the host's mu (~0.03 absolute on a real EFW cross-check), which would
    # silently break parity with the host pipeline this file's smoke test
    # cross-checks against.
    _EPS = 1e-8
    precision = 1.0 / (vars_ + _EPS)
    denom = precision.sum()
    mu_pooled = float((mus * precision).sum() / (denom + _EPS))

    aleatoric_var = float(vars_.mean())

    max_penalty_var = config.get(f"fs_penalty_var_{task}")
    power = config.get("fs_penalty_power", 2.0)
    within_terms: List[float] = []
    for s in sweeps:
        restart_var = getattr(s, f"within_var_{task}")
        restart_term = restart_var if restart_var is not None else 0.0
        penalty_term = 0.0
        has_penalty_signal = max_penalty_var is not None and s.scan_quality_score is not None
        if has_penalty_signal:
            penalty_term = float(max_penalty_var * (1.0 - s.scan_quality_score) ** power)
        if restart_var is not None or has_penalty_signal:
            within_terms.append(max(restart_term, penalty_term))
    within_var = float(np.mean(within_terms)) if within_terms else 0.0

    between_var = float(mus.var(ddof=1)) if len(sweeps) > 1 else 0.0

    total_var = aleatoric_var + within_var + between_var
    return {
        "mu": mu_pooled, "aleatoric_var": aleatoric_var, "within_var": within_var,
        "between_var": between_var, "total_var": total_var, "sigma": float(np.sqrt(total_var)),
        "n_sweeps": len(sweeps),
    }


# --------------------------------------------------------------------------- #
# The one entry point: raw per-sweep model output -> the operator card dict     #
# --------------------------------------------------------------------------- #
def build_operator_card(
    patient_id: str, center: str, mode: str,
    sweeps: Sequence[PortableSweep],
    grid: GrowthReferenceGrid, config: dict,
) -> dict:
    """Raw model output for EVERY sweep of one exam -> the exact same dict
    shape as `inference/subject_prediction.py::SubjectPrediction.to_operator_dict()`
    -- this is the payload the operator's app renders as the clinical card.

    REPLACES the old single-(mu,var) signature (Defect 1.3): aggregates
    across sweeps via `aggregate_sweeps_portable` (the real three-way
    decomposition, not aleatoric-only pooling) before classifying/deciding
    the action, so the reported sigma -- and therefore the REFER gate -- is
    no longer systematically understated."""
    ga_agg = aggregate_sweeps_portable(sweeps, "ga", config)
    efw_agg = aggregate_sweeps_portable(sweeps, "efw", config)
    mu_ga, ga_sigma = ga_agg["mu"], ga_agg["sigma"]
    mu_efw, efw_sigma = efw_agg["mu"], efw_agg["sigma"]

    quality_scores = [s.scan_quality_score for s in sweeps if s.scan_quality_score is not None]
    mean_scan_quality = float(np.mean(quality_scores)) if quality_scores else float("nan")

    point = classify_growth_portable(mu_ga, mu_efw, grid, config)
    mc = mc_propagate_portable(mu_ga, ga_sigma, mu_efw, efw_sigma, grid, config)
    reasons = action_reasons_portable(
        ga_sigma=ga_sigma, efw_sigma=efw_sigma, growth_category=point["category"],
        severe_sga=point["severe_sga"], lbw=point["lbw"], macrosomia=point["macrosomia"],
        p_sga=mc["p_sga"], p_lga=mc["p_lga"], config=config,
    )
    action = "CONTINUE_CARE" if reasons == ("reliable_normal_range",) else "REFER"
    band = confidence_band_portable(ga_sigma, config)

    ga_lo_days, ga_hi_days = mu_ga - _CI_Z * ga_sigma, mu_ga + _CI_Z * ga_sigma
    efw_lo, efw_hi = mu_efw - _CI_Z * efw_sigma, mu_efw + _CI_Z * efw_sigma

    return {
        "patient_id": patient_id, "center": center, "mode": mode,
        "ga_days": round(mu_ga, 1), "ga_sigma_days": round(ga_sigma, 2),
        "ga_ci95_days": [round(ga_lo_days, 1), round(ga_hi_days, 1)],
        "ga_weeks": round(mu_ga / 7.0, 1),
        "ga_range_weeks": [int(round(ga_lo_days / 7.0)), int(round(ga_hi_days / 7.0))],
        "efw_grams": round(mu_efw, 0), "efw_sigma_grams": round(efw_sigma, 0),
        "efw_ci95_grams": [round(efw_lo, 0), round(efw_hi, 0)],
        "confidence_band": band,
        "growth_category": point["category"], "severe_sga": point["severe_sga"],
        "lbw": point["lbw"], "macrosomia": point["macrosomia"],
        "percentile": round(point["percentile"], 1),
        "mc_p_sga": round(mc["p_sga"], 3), "mc_p_lga": round(mc["p_lga"], 3),
        "recommended_action": action, "action_reasons": list(reasons),
        "scan_quality_score": mean_scan_quality,
    }


# --------------------------------------------------------------------------- #
# Host export half: write the grid + config JSON that the portable half above  #
# reads. Runs on the HOST at export time, not on-device -- pandas/scipy are     #
# fine here, hence the lazy imports (see module docstring).                    #
# --------------------------------------------------------------------------- #
def export_operator_bundle(
    output_dir: str, growth_curve: str = "intergrowth",
    thresholds_json: str = None, model_name: str = "ga_efw", version: str = "v1",
    mc_n_samples: int = 1000, mc_seed: int = 0,
    fs_penalty_var_ga: Optional[float] = None, fs_penalty_var_efw: Optional[float] = None,
    fs_penalty_power: float = 2.0,
) -> Dict[str, str]:
    """Write the growth reference grid, the operator config, and a copy of
    this file (so an engineer gets the portable half alongside the model
    files, one directory, no separate checkout needed) into `output_dir` --
    the same directory `export.py` writes the model export into.

    `thresholds_json`: path to a `ReferGateThresholds` record from
    `experiment.py refer-thresholds` (run against a labeled val/monitor set --
    see that command's docstring). Omit to bundle the structurally-inert
    `inf` defaults, same convention as `PredictConfig`'s own default -- never
    substitutes a guessed number.

    `fs_penalty_var_ga`/`fs_penalty_var_efw`: the frame-selection quality-based
    within-sweep variance floor (days^2 / grams^2 at scan_quality_score=0) fed
    to `aggregate_sweeps_portable`. Left `None` (-> JSON `null`) unless a
    caller has actually calibrated them against held-out data -- same
    "never fabricate" stance as `t_ga`/`t_efw` defaulting to `inf`. `k`,
    `detector_alpha`, `kmeans_seed` are the REAL selection-pipeline constants
    (not calibration-pending placeholders) -- imported from `EmbeddingConfig`'s
    own defaults so this bundle can't silently drift from the values the
    model was actually trained/selected with.
    """
    import shutil

    from src.evaluation.selective_prediction import GA_THRESHOLDS_DAYS
    from src.growth.classify import (
        LBW_THRESHOLD_G, LGA_THRESHOLD, MACROSOMIA_THRESHOLD_G, SEVERE_SGA_THRESHOLD, SGA_THRESHOLD, TERM_GA_DAYS,
    )
    from src.growth.reference_tables import load_reference_table
    from src.inference.subject_prediction import _BORDERLINE_MC_PROB
    from src.selection.embeddings import EmbeddingConfig   # torch-free import, see that module's docstring
    from src.selection.weighted_kmeans import KMeansConfig  # this half runs on the HOST (torch is fine here)

    os.makedirs(output_dir, exist_ok=True)
    base_name = f"{model_name}_{growth_curve}"

    # --- growth reference grid, as portable JSON (real table, host-loaded) ---
    table = load_reference_table(growth_curve)
    rows = [
        {
            "ga_days": float(ga),
            **{f"p{int(p)}": float(table.percentile_values[p][i]) for p in table.percentile_list},
        }
        for i, ga in enumerate(table.ga_days)
    ]
    grid_path = os.path.join(output_dir, f"{base_name}_growth_reference_{version}.json")
    with open(grid_path, "w") as f:
        json.dump(rows, f, indent=2)

    # --- T_GA/T_EFW: real if derived, structurally inert (inf) otherwise ---
    t_ga, t_efw = float("inf"), float("inf")
    thresholds_source = "none (structurally inert, no real risk-coverage curve derived yet)"
    if thresholds_json:
        with open(thresholds_json) as f:
            th = json.load(f)
        t_ga, t_efw, thresholds_source = th["t_ga_days"], th["t_efw_grams"], thresholds_json

    default_embed_cfg = EmbeddingConfig()
    default_kmeans_cfg = KMeansConfig()
    config = {
        "model_name": model_name, "version": version, "growth_curve": growth_curve,
        "sga_threshold_pct": SGA_THRESHOLD, "lga_threshold_pct": LGA_THRESHOLD,
        "severe_sga_threshold_pct": SEVERE_SGA_THRESHOLD,
        "lbw_threshold_g": LBW_THRESHOLD_G, "macrosomia_threshold_g": MACROSOMIA_THRESHOLD_G,
        "term_ga_days": TERM_GA_DAYS,   # Phase 4.2: lbw/macrosomia term-gate, supersedes O1
        "borderline_mc_prob": _BORDERLINE_MC_PROB,
        "mc_n_samples": mc_n_samples, "mc_seed": mc_seed,
        "ga_band_high_max_days": GA_THRESHOLDS_DAYS.high_max,
        "ga_band_medium_max_days": GA_THRESHOLDS_DAYS.medium_max,
        "t_ga_days": t_ga, "t_efw_grams": t_efw, "thresholds_source": thresholds_source,
        # Defect 1.3 (aggregate_sweeps_portable): penalty values are null unless a caller
        # has actually calibrated them (never fabricated); k/detector_alpha/kmeans_seed are
        # real selection-pipeline constants, sourced from their own dataclass defaults so
        # this bundle can't silently drift from what the model was trained/selected with.
        "fs_penalty_var_ga": fs_penalty_var_ga, "fs_penalty_var_efw": fs_penalty_var_efw,
        "fs_penalty_power": fs_penalty_power,
        "k": default_embed_cfg.k, "detector_alpha": default_embed_cfg.confidence_threshold,
        "kmeans_seed": default_kmeans_cfg.seed,
    }
    config_path = os.path.join(output_dir, f"{model_name}_operator_config_{version}.json")
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    # --- this file itself, copied alongside (the portable reference implementation) ---
    pipeline_dst = os.path.join(output_dir, "operator_pipeline_reference.py")
    shutil.copy(__file__, pipeline_dst)

    return {
        "growth_reference": grid_path, "operator_config": config_path,
        "operator_pipeline_reference": pipeline_dst,
    }


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test: the portable half in isolation, THEN a cross-check  #
# of export_operator_bundle + the portable half against the REAL host pipeline  #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import tempfile

    tmp = tempfile.mkdtemp(prefix="operator_pipeline_smoke_")
    # A tiny synthetic 2-row grid (22wk, 28wk) -- enough to exercise interpolation,
    # extrapolation, and out-of-range clamping without needing the real CSV.
    grid_rows = [
        {"ga_days": 22 * 7, "p3": 400.0, "p10": 460.0, "p50": 500.0, "p90": 540.0, "p97": 600.0},
        {"ga_days": 28 * 7, "p3": 892.0, "p10": 951.0, "p50": 1097.0, "p90": 1277.0, "p97": 1376.0},
        {"ga_days": 40 * 7, "p3": 2400.0, "p10": 2700.0, "p50": 3300.0, "p90": 3900.0, "p97": 4200.0},
    ]
    grid_path = os.path.join(tmp, "grid.json")
    with open(grid_path, "w") as f:
        json.dump(grid_rows, f)
    grid = GrowthReferenceGrid.from_json(grid_path)
    assert grid.percentile_list == [3.0, 10.0, 50.0, 90.0, 97.0]
    print(f"[1/11] GrowthReferenceGrid.from_json OK: loaded {len(grid.ga_days)} rows, "
          f"percentiles={grid.percentile_list}")

    config = {
        "sga_threshold_pct": 10.0, "lga_threshold_pct": 90.0, "severe_sga_threshold_pct": 3.0,
        "lbw_threshold_g": 2500.0, "macrosomia_threshold_g": 4000.0, "term_ga_days": 259.0,
        "borderline_mc_prob": 0.10,
        "mc_n_samples": 2000, "mc_seed": 0,
        "ga_band_high_max_days": 7.0, "ga_band_medium_max_days": 14.0,
        "t_ga_days": float("inf"), "t_efw_grams": float("inf"),
    }

    # --- 2. classify_growth_portable: exact-row hand-check at 28wk (matches growth/classify.py's own) ---
    c_median = classify_growth_portable(28 * 7, 1097.0, grid, config)
    assert c_median["category"] == "AGA" and not c_median["severe_sga"]
    c_severe = classify_growth_portable(28 * 7, 850.0, grid, config)
    assert c_severe["category"] == "SGA" and c_severe["severe_sga"]
    print(f"[2/11] classify_growth_portable OK: 1097g@28wk -> AGA, 850g@28wk -> SGA(severe)")

    # --- 3. mc_propagate_portable: near-zero sigma collapses to point estimate ---
    mc_tiny = mc_propagate_portable(28 * 7, 0.01, 1097.0, 0.01, grid, config)
    assert mc_tiny["p_aga"] > 0.99
    print(f"[3/11] mc_propagate_portable OK: near-zero sigma -> P(AGA)={mc_tiny['p_aga']:.3f}")

    # --- 4. action policy: abnormal finding -> REFER; nothing fires -> CONTINUE_CARE ---
    reasons_sga = action_reasons_portable(1.0, 1.0, "SGA", True, False, False, 0.9, 0.0, config)
    assert reasons_sga == ("abnormal_finding_sga_confident_severe",)
    reasons_clean = action_reasons_portable(1.0, 1.0, "AGA", False, False, False, 0.01, 0.01, config)
    assert reasons_clean == ("reliable_normal_range",)
    print(f"[4/11] action_reasons_portable OK: severe SGA -> {reasons_sga}; clean -> {reasons_clean}")

    # --- 5. aggregate_sweeps_portable: hand-checkable 3-sweep case, both tasks --
    #        exercises the EXACT three-way decomposition math (mirrors aggregate.py's
    #        own hand-checks) plus the quality-penalty mechanism ---
    three_sweeps = [
        PortableSweep(mu_ga=140.0, var_ga=4.0, mu_efw=900.0, var_efw=100.0, scan_quality_score=0.9),
        PortableSweep(mu_ga=150.0, var_ga=4.0, mu_efw=950.0, var_efw=100.0, scan_quality_score=0.8),
        PortableSweep(mu_ga=160.0, var_ga=4.0, mu_efw=1000.0, var_efw=100.0, scan_quality_score=0.85),
    ]
    ga_result = aggregate_sweeps_portable(three_sweeps, "ga", config)
    expected_between_ga = float(np.array([140.0, 150.0, 160.0]).var(ddof=1))
    assert np.isclose(ga_result["aleatoric_var"], 4.0)
    assert np.isclose(ga_result["between_var"], expected_between_ga)
    assert ga_result["within_var"] == 0.0, "no fs_penalty_var_ga configured -> no penalty signal -> within_var=0"
    assert np.isclose(ga_result["total_var"], 4.0 + expected_between_ga)
    assert ga_result["n_sweeps"] == 3
    try:
        aggregate_sweeps_portable([], "ga", config)
        raise AssertionError("expected ValueError for empty sweep list")
    except ValueError as e:
        pass
    try:
        aggregate_sweeps_portable(three_sweeps, "bogus_task", config)
        raise AssertionError("expected ValueError for invalid task")
    except ValueError as e:
        pass
    print(f"[5/11] aggregate_sweeps_portable OK: 3 disagreeing sweeps -> between_var={ga_result['between_var']:.2f} "
          f"(hand-check: sample var of GA means = {expected_between_ga:.2f}); empty/bad-task inputs rejected")

    # --- quality-penalty mechanism: with fs_penalty_var_ga configured, a poor-quality
    #     sweep (no restart signal) still widens within_var, same mechanism as aggregate.py ---
    cfg_with_penalty = dict(config, fs_penalty_var_ga=100.0, fs_penalty_power=2.0)
    poor_quality_sweeps = [PortableSweep(mu_ga=150.0, var_ga=4.0, mu_efw=950.0, var_efw=100.0, scan_quality_score=0.2)]
    penalty_result = aggregate_sweeps_portable(poor_quality_sweeps, "ga", cfg_with_penalty)
    expected_penalty = 100.0 * (1 - 0.2) ** 2
    assert np.isclose(penalty_result["within_var"], expected_penalty)
    print(f"[quality-penalty] OK: single sweep, quality=0.2, fs_penalty_var_ga=100 -> "
          f"within_var={penalty_result['within_var']:.1f} (hand-check: {expected_penalty:.1f})")

    # --- 6. build_operator_card: full pipeline (multi-sweep), correct shape, correct action.
    #        Term (40wk), median EFW (3300g, AGA, not LBW/macrosomia), single tight sweep -> clean CONTINUE_CARE ---
    single_sweep = [PortableSweep(mu_ga=40 * 7, var_ga=4.0, mu_efw=3300.0, var_efw=2500.0, scan_quality_score=0.9)]
    card = build_operator_card("p1", "barcelona", "thorough", single_sweep, grid, config)
    assert card["recommended_action"] == "CONTINUE_CARE", card["action_reasons"]
    assert set(card.keys()) == {
        "patient_id", "center", "mode", "ga_days", "ga_sigma_days", "ga_ci95_days",
        "ga_weeks", "ga_range_weeks", "efw_grams", "efw_sigma_grams", "efw_ci95_grams",
        "confidence_band", "growth_category", "severe_sga", "lbw", "macrosomia",
        "percentile", "mc_p_sga", "mc_p_lga", "recommended_action", "action_reasons",
        "scan_quality_score",
    }
    assert np.isclose(card["scan_quality_score"], 0.9)
    try:
        build_operator_card("p1", "barcelona", "thorough", [], grid, config)
        raise AssertionError("expected ValueError for zero sweeps")
    except ValueError:
        pass
    print(f"[6/11] build_operator_card OK: full key set matches SubjectPrediction.to_operator_dict(), "
          f"action={card['recommended_action']}, scan_quality_score={card['scan_quality_score']}; "
          f"zero-sweep input correctly rejected")

    # --- 7. determinism: same (mu,var,seed) -> byte-identical MC probabilities across calls ---
    det_sweeps = [PortableSweep(mu_ga=30 * 7, var_ga=9.0, mu_efw=970.0, var_efw=3600.0)]
    card_a = build_operator_card("p1", "barcelona", "thorough", det_sweeps, grid, config)
    card_b = build_operator_card("p1", "barcelona", "thorough", det_sweeps, grid, config)
    assert card_a["mc_p_sga"] == card_b["mc_p_sga"] and card_a["percentile"] == card_b["percentile"]
    print(f"[7/11] determinism OK: identical inputs -> identical mc_p_sga={card_a['mc_p_sga']}")

    # --- 8. export_operator_bundle: writes all three artifacts, using the REAL intergrowth table,
    #        and the bundled grid matches the real host table exactly (not a re-typed copy).
    #        Also verifies the Defect-1.3 config keys land correctly. ---
    from src.growth.reference_tables import get_percentile as _host_get_percentile

    written = export_operator_bundle(
        tmp, growth_curve="intergrowth", model_name="ga_efw", version="v1",
        fs_penalty_var_ga=50.0, fs_penalty_var_efw=80000.0, fs_penalty_power=2.5,
    )
    assert all(os.path.exists(p) for p in written.values())
    with open(written["operator_config"]) as f:
        real_config = json.load(f)
    assert real_config["sga_threshold_pct"] == 10.0 and real_config["t_ga_days"] == float("inf")
    assert real_config["fs_penalty_var_ga"] == 50.0 and real_config["fs_penalty_var_efw"] == 80000.0
    assert real_config["fs_penalty_power"] == 2.5
    assert real_config["k"] == 16 and real_config["detector_alpha"] == 0.25 and real_config["kmeans_seed"] == 0

    # a bundle with NO calibrated penalty -> nulls, never a fabricated number
    written_nopenalty = export_operator_bundle(tmp, growth_curve="intergrowth", model_name="ga_efw_nopenalty", version="v1")
    with open(written_nopenalty["operator_config"]) as f:
        nopenalty_config = json.load(f)
    assert nopenalty_config["fs_penalty_var_ga"] is None and nopenalty_config["fs_penalty_var_efw"] is None

    real_grid = GrowthReferenceGrid.from_json(written["growth_reference"])
    ga_test, efw_test = 28 * 7, 1097.0
    portable_pct, portable_oor = real_grid.percentile_for_value(ga_test, efw_test)
    host_pct, _host_z, host_oor = _host_get_percentile(ga_test, efw_test, curve="intergrowth")
    assert abs(portable_pct - host_pct) < 1e-6 and portable_oor == host_oor
    print(f"[8/11] export_operator_bundle OK: wrote {sorted(written)}; bundled grid matches the real "
          f"host table exactly (28wk/1097g: portable={portable_pct:.4f} host={host_pct:.4f}); "
          f"fs_penalty_var_ga/efw round-trip when given, null when omitted (never fabricated)")

    # --- 9. THE cross-check that matters: build_operator_card vs the REAL host pipeline
    #        (growth/classify.py + growth/mc_propagation.py + inference/aggregate.py +
    #        inference/subject_prediction.py), 3 DISAGREEING sweeps, same seed -> the SAME
    #        operator card field-for-field, not an approximation. Exercises the real
    #        three-way decomposition on BOTH sides, not a single-sweep degenerate case. ---
    from src.inference.aggregate import FrameSelectionUncertaintyConfig, SweepPrediction, aggregate_sweeps_to_subject
    from src.inference.subject_prediction import build_subject_prediction

    xcheck_sweeps = [
        PortableSweep(mu_ga=30 * 7 + 3, var_ga=20.0, mu_efw=1400.0, var_efw=6000.0, scan_quality_score=0.9),
        PortableSweep(mu_ga=30 * 7 + 9, var_ga=25.0, mu_efw=1480.0, var_efw=6800.0, scan_quality_score=0.7),
        PortableSweep(mu_ga=30 * 7 - 4, var_ga=30.0, mu_efw=1420.0, var_efw=7200.0, scan_quality_score=0.85),
    ]   # non-tabulated GA deliberately; sweeps disagree on both mu and var

    # real_config carries fs_penalty_var_ga/efw=50.0/80000.0 from step 8 -- the host side must
    # apply the SAME quality-penalty mechanism (via FrameSelectionUncertaintyConfig) or the two
    # sides would diverge on within_var even though both are "correct" under different configs
    host_ga_sweeps = [SweepPrediction(mu=s.mu_ga, var=s.var_ga, scan_quality_score=s.scan_quality_score)
                     for s in xcheck_sweeps]
    host_efw_sweeps = [SweepPrediction(mu=s.mu_efw, var=s.var_efw, scan_quality_score=s.scan_quality_score)
                       for s in xcheck_sweeps]
    host_ga_cfg = FrameSelectionUncertaintyConfig(
        max_penalty_var=real_config["fs_penalty_var_ga"], power=real_config["fs_penalty_power"])
    host_efw_cfg = FrameSelectionUncertaintyConfig(
        max_penalty_var=real_config["fs_penalty_var_efw"], power=real_config["fs_penalty_power"])
    host_ga_agg = aggregate_sweeps_to_subject(host_ga_sweeps, fs_uncertainty_cfg=host_ga_cfg)
    host_efw_agg = aggregate_sweeps_to_subject(host_efw_sweeps, fs_uncertainty_cfg=host_efw_cfg)
    # predict.py::predict_subject's own convention: mean scan_quality_score across sweeps
    xcheck_mean_quality = float(np.mean([s.scan_quality_score for s in xcheck_sweeps]))
    host_sp = build_subject_prediction(
        "p_cross_check", "barcelona", host_ga_agg, host_efw_agg,
        growth_curve="intergrowth", mc_n_samples=real_config["mc_n_samples"], mc_seed=real_config["mc_seed"],
        t_ga=float("inf"), t_efw=float("inf"), scan_quality_score=xcheck_mean_quality,
    )
    host_card = host_sp.to_operator_dict()

    portable_ga_agg = aggregate_sweeps_portable(xcheck_sweeps, "ga", real_config)
    portable_efw_agg = aggregate_sweeps_portable(xcheck_sweeps, "efw", real_config)
    assert np.isclose(portable_ga_agg["mu"], host_ga_agg.mu) and np.isclose(portable_ga_agg["sigma"], host_ga_agg.sigma)
    assert np.isclose(portable_efw_agg["mu"], host_efw_agg.mu) and np.isclose(portable_efw_agg["sigma"], host_efw_agg.sigma)

    portable_card = build_operator_card(
        "p_cross_check", "barcelona", "thorough", xcheck_sweeps, real_grid, real_config,
    )
    shared_keys = set(host_card) & set(portable_card)
    mismatches = {k: (host_card[k], portable_card[k]) for k in shared_keys if host_card[k] != portable_card[k]}
    assert not mismatches, f"portable pipeline diverges from the real host pipeline: {mismatches}"
    print(f"[9/11] CROSS-CHECK OK (3 disagreeing sweeps): build_operator_card() == the real host "
          f"pipeline's to_operator_dict() on every field, INCLUDING scan_quality_score "
          f"(mc_p_sga={host_card['mc_p_sga']} on both, action={host_card['recommended_action']} "
          f"on both, ga_sigma_days={host_card['ga_sigma_days']} on both -- the real three-way "
          f"decomposition, not aleatoric-only)")

    # --- 10. THE REGRESSION WITNESS: with t_ga_days set strictly between sqrt(mean aleatoric)
    #         and sqrt(total_var), the OLD aleatoric-only device path (plain inverse-variance
    #         pool across sweeps, no between/within term -- what the pre-fix device literally
    #         computed) must give CONTINUE_CARE, while the FIXED aggregate_sweeps_portable path
    #         must give REFER with high_uncertainty_ga. This fails if anyone reverts the fix. ---
    witness_sweeps = [
        PortableSweep(mu_ga=196.0, var_ga=16.0, mu_efw=1800.0, var_efw=40000.0),
        PortableSweep(mu_ga=226.0, var_ga=16.0, mu_efw=1800.0, var_efw=40000.0),
        PortableSweep(mu_ga=211.0, var_ga=16.0, mu_efw=1800.0, var_efw=40000.0),
    ]   # 3 sweeps disagreeing by up to 30 days on GA -- real between-sweep signal
    fixed_ga = aggregate_sweeps_portable(witness_sweeps, "ga", config)
    # OLD (pre-fix) behavior: plain precision-weighted pool, aleatoric-only, no between/within term
    mus_w = np.array([s.mu_ga for s in witness_sweeps])
    vars_w = np.array([s.var_ga for s in witness_sweeps])
    precision_w = 1.0 / vars_w
    old_sigma = float(np.sqrt(1.0 / precision_w.sum()))
    fixed_sigma = fixed_ga["sigma"]
    assert old_sigma < fixed_sigma, \
        "sanity: the old aleatoric-only pooling must understate sigma vs. the fixed three-way decomposition"

    witness_t_ga = (old_sigma + fixed_sigma) / 2.0   # strictly between the two
    assert old_sigma < witness_t_ga < fixed_sigma
    witness_config = dict(config, t_ga_days=witness_t_ga)

    old_reasons = action_reasons_portable(
        ga_sigma=old_sigma, efw_sigma=0.0, growth_category="AGA", severe_sga=False,
        lbw=False, macrosomia=False, p_sga=0.0, p_lga=0.0, config=witness_config,
    )
    fixed_reasons = action_reasons_portable(
        ga_sigma=fixed_sigma, efw_sigma=0.0, growth_category="AGA", severe_sga=False,
        lbw=False, macrosomia=False, p_sga=0.0, p_lga=0.0, config=witness_config,
    )
    assert old_reasons == ("reliable_normal_range",), \
        f"REGRESSION WITNESS SETUP: old aleatoric-only sigma={old_sigma:.2f} must fall BELOW " \
        f"t_ga_days={witness_t_ga:.2f} (CONTINUE_CARE), got reasons={old_reasons}"
    assert "high_uncertainty_ga" in fixed_reasons, \
        f"FIX REGRESSION: fixed three-way sigma={fixed_sigma:.2f} must exceed t_ga_days=" \
        f"{witness_t_ga:.2f} and trigger REFER/high_uncertainty_ga, got reasons={fixed_reasons} " \
        f"-- fails if aggregate_sweeps_portable stops including between_var"
    print(f"[10/11] REGRESSION WITNESS OK: old aleatoric-only sigma={old_sigma:.2f}d -> CONTINUE_CARE; "
          f"fixed (aleatoric+between) sigma={fixed_sigma:.2f}d -> REFER/high_uncertainty_ga "
          f"at t_ga_days={witness_t_ga:.2f} (strictly between the two)")

    # --- 11. PortableSweep validation guards mirror aggregate.py's SweepPrediction ---
    try:
        PortableSweep(mu_ga=100.0, var_ga=-1.0, mu_efw=1000.0, var_efw=100.0)
        raise AssertionError("expected ValueError for negative var_ga")
    except ValueError:
        pass
    try:
        PortableSweep(mu_ga=100.0, var_ga=1.0, mu_efw=1000.0, var_efw=100.0, scan_quality_score=1.5)
        raise AssertionError("expected ValueError for out-of-range scan_quality_score")
    except ValueError:
        pass
    print("[11/11] PortableSweep validation OK: negative variance and out-of-range scan_quality_score rejected")

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n[smoke] operator_pipeline.py OK")


# --------------------------------------------------------------------------- #
# CLI: export a real bundle (vs. the smoke test's synthetic grid)               #
# --------------------------------------------------------------------------- #
def _cli() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Export the portable growth/operator-card bundle for on-device deployment")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--growth-curve", default="intergrowth", choices=("intergrowth", "marsal", "who_kiserud"))
    ap.add_argument("--thresholds-json", default=None,
                    help="ReferGateThresholds JSON from 'experiment.py refer-thresholds' -- omit to "
                         "bundle structurally-inert (inf) T_GA/T_EFW")
    ap.add_argument("--model-name", default="ga_efw")
    ap.add_argument("--version", default="v1")
    ap.add_argument("--mc-n-samples", type=int, default=1000)
    ap.add_argument("--mc-seed", type=int, default=0)
    ap.add_argument("--fs-penalty-var-ga", type=float, default=None,
                    help="calibrated within-sweep variance floor (days^2) at scan_quality_score=0; "
                         "omit to bundle null (never fabricate an uncalibrated number)")
    ap.add_argument("--fs-penalty-var-efw", type=float, default=None,
                    help="same as --fs-penalty-var-ga, in grams^2")
    ap.add_argument("--fs-penalty-power", type=float, default=2.0)
    args = ap.parse_args()

    written = export_operator_bundle(
        args.out_dir, growth_curve=args.growth_curve, thresholds_json=args.thresholds_json,
        model_name=args.model_name, version=args.version,
        mc_n_samples=args.mc_n_samples, mc_seed=args.mc_seed,
        fs_penalty_var_ga=args.fs_penalty_var_ga, fs_penalty_var_efw=args.fs_penalty_var_efw,
        fs_penalty_power=args.fs_penalty_power,
    )
    print(f"[operator-export] wrote: {written}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        _cli()
    else:
        _smoke_test()
