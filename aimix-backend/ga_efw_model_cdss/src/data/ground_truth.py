"""
src/data/ground_truth.py
 
Per `coding_requirements.md` §2: EFW ground truth per center (heterogeneous
by design).
    spain            -> EFW = biometry-derived `efw_grams` (pass-through;
                        this is also the training label basis).
    rabai / nairobi   -> EFW ground truth via **Marsal back-calculation** from
                        `birth_weight_g` + `birth_ga_days` to the expected
                        weight AT SCAN GA (table interpolation).
Returns an explicit `efw_gt_source in {biometry, birthweight_backcalc}` per
subject, matching `evaluation/common.py::EFW_GT_SOURCES` exactly, so nothing
downstream can accidentally pool the two references.
 
Back-calculation method (percentile-preservation), spelled out since the spec
names the outcome ("Marsal back-calculation") but not the exact mechanism:
the delivered birth weight implies a percentile against the growth curve AT
THE GA OF BIRTH. This module assumes that percentile was held roughly
constant across the third trimester (a fetus running large-for-age at 40
weeks was plausibly running large-for-age at 28 weeks too) and reads the SAME
percentile back off the curve at the scan's (earlier) GA. This is the
standard method described in the reference literature this project already
cites (`s41746025017040.pdf`: "fetal weight at scan time was extrapolated
from the birth weight using the Marsal growth curve") -- flag if your team's
actual back-calculation differs (e.g. a log-z-score-preservation variant
instead of percentile-preservation; the two are close but not identical when
the curve's spread is asymmetric).
 
MARSAL IS NOT YET SOURCED (see `data/growth_references/SOURCES.md`). `curve`
defaults to `"marsal"`, matching the spec's real production intent -- calling
with that default raises `ReferenceNotSourcedError` from
`growth/reference_tables.py`, the same loud-not-silent behavior used
everywhere else this dependency appears. The smoke test below explicitly
passes `curve="intergrowth"` to exercise the actual back-calculation MATH,
and says so at every assertion -- this is NOT production-correct EFW ground
truth for rabai/nairobi until Marsal is sourced; silently substituting
INTERGROWTH for Marsal in real ground-truth data would misrepresent what the
Kenyan sites' labels are actually based on.
 
Run the synthetic smoke test:  ``python -m src.data.ground_truth``
"""
from __future__ import annotations
 
from dataclasses import dataclass
from typing import Optional
 
from src.growth.reference_tables import ReferenceNotSourcedError, load_reference_table
 
BIOMETRY = "biometry"
BIRTHWEIGHT_BACKCALC = "birthweight_backcalc"
EFW_GT_SOURCES = (BIOMETRY, BIRTHWEIGHT_BACKCALC)   # matches evaluation/common.py::EFW_GT_SOURCES exactly
 
_CENTER_METHOD = {"spain": BIOMETRY, "rabai": BIRTHWEIGHT_BACKCALC, "nairobi": BIRTHWEIGHT_BACKCALC}
 
 
@dataclass
class ResolvedGroundTruth:
    efw_grams: float
    efw_gt_source: str
    curve: Optional[str] = None                  # growth reference used for back-calc; None for biometry pass-through
    birth_percentile: Optional[float] = None      # the percentile assumed preserved from birth back to scan GA
 
 
def _backcalculate_efw(birth_weight_g: float, birth_ga_days: float, scan_ga_days: float, curve: str) -> ResolvedGroundTruth:
    if scan_ga_days > birth_ga_days:
        raise ValueError(
            f"scan_ga_days ({scan_ga_days}) must be <= birth_ga_days ({birth_ga_days}) -- "
            f"back-calculation only makes sense for a scan that happened before delivery"
        )
    table = load_reference_table(curve)   # raises ReferenceNotSourcedError for curve='marsal' until sourced
    birth_percentile, _ = table.percentile_for_value(birth_ga_days, birth_weight_g)
    efw_at_scan, _ = table.value_for_percentile(scan_ga_days, birth_percentile)
    return ResolvedGroundTruth(
        efw_grams=efw_at_scan, efw_gt_source=BIRTHWEIGHT_BACKCALC,
        curve=curve, birth_percentile=birth_percentile,
    )
 
 
def resolve_efw_ground_truth(
    center: str, scan_ga_days: float,
    efw_grams: Optional[float] = None,
    birth_weight_g: Optional[float] = None, birth_ga_days: Optional[float] = None,
    curve: str = "marsal",
) -> ResolvedGroundTruth:
    """Dispatches by center per the locked site convention. Raises `ValueError`
    if the inputs required for THAT center's method are missing -- never
    silently falls back to the other method (e.g. never quietly uses
    biometry `efw_grams` for a Kenyan site just because it happens to be
    present in a merged CSV column)."""
    if center not in _CENTER_METHOD:
        raise ValueError(f"center must be one of {tuple(_CENTER_METHOD)}; got {center!r}")
 
    method = _CENTER_METHOD[center]
    if method == BIOMETRY:
        if efw_grams is None:
            raise ValueError(f"center={center!r} requires efw_grams (biometry-derived); got None")
        return ResolvedGroundTruth(efw_grams=float(efw_grams), efw_gt_source=BIOMETRY)
 
    if birth_weight_g is None or birth_ga_days is None:
        raise ValueError(
            f"center={center!r} requires birth_weight_g AND birth_ga_days for back-calculation; "
            f"got birth_weight_g={birth_weight_g}, birth_ga_days={birth_ga_days}"
        )
    return _backcalculate_efw(birth_weight_g, birth_ga_days, scan_ga_days, curve=curve)
 
 
# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    # --- 1. spain: pure pass-through, no growth-curve dependency at all ---
    r_spain = resolve_efw_ground_truth("spain", scan_ga_days=196.0, efw_grams=950.0)
    assert r_spain.efw_grams == 950.0 and r_spain.efw_gt_source == BIOMETRY and r_spain.curve is None
    print(f"[1/5] spain pass-through OK: efw_grams={r_spain.efw_grams}, source={r_spain.efw_gt_source}, "
          f"no growth curve touched")
 
    # --- 2. rabai/nairobi: back-calc requires birth fields, raises (not silently falls back) otherwise ---
    try:
        resolve_efw_ground_truth("rabai", scan_ga_days=200.0, efw_grams=1000.0)   # only biometry-style field given
        raise AssertionError("expected ValueError for missing birth_weight_g/birth_ga_days")
    except ValueError as e:
        print(f"[2/5] missing birth fields correctly rejected (does NOT fall back to efw_grams): {e}")
 
    # --- 3. back-calc mechanics, exercised with curve='intergrowth' (real math, NOT claiming Marsal --
    #        see module docstring). Birth weight at exactly the 50th percentile at birth GA must
    #        back-calculate to exactly the 50th percentile value at the earlier scan GA. ---
    birth_ga, scan_ga = 40 * 7, 28 * 7
    table = load_reference_table("intergrowth")
    birth_weight_50th, _ = table.value_for_percentile(birth_ga, 50.0)
    r_backcalc = resolve_efw_ground_truth(
        "rabai", scan_ga_days=scan_ga, birth_weight_g=birth_weight_50th, birth_ga_days=birth_ga,
        curve="intergrowth",
    )
    expected_efw, _ = table.value_for_percentile(scan_ga, 50.0)
    assert abs(r_backcalc.birth_percentile - 50.0) < 0.1
    assert abs(r_backcalc.efw_grams - expected_efw) < 1.0
    assert r_backcalc.efw_gt_source == BIRTHWEIGHT_BACKCALC
    print(f"[3/5] percentile-preservation back-calc OK (curve='intergrowth', demonstrating the mechanism only): "
          f"birth weight exactly at the 50th percentile -> back-calculated scan-GA EFW={r_backcalc.efw_grams:.1f}g "
          f"(table's true 50th at scan GA = {expected_efw:.1f}g)")
 
    # --- 4. an off-median birth percentile is correctly preserved too (not just the trivial 50th case) ---
    birth_weight_90th, _ = table.value_for_percentile(birth_ga, 90.0)
    r_90th = resolve_efw_ground_truth(
        "nairobi", scan_ga_days=scan_ga, birth_weight_g=birth_weight_90th, birth_ga_days=birth_ga,
        curve="intergrowth",
    )
    expected_90th_at_scan, _ = table.value_for_percentile(scan_ga, 90.0)
    assert abs(r_90th.birth_percentile - 90.0) < 0.1
    assert abs(r_90th.efw_grams - expected_90th_at_scan) < 1.0
    print(f"[4/5] off-median (90th percentile) back-calc OK: preserved percentile={r_90th.birth_percentile:.1f}, "
          f"back-calculated EFW={r_90th.efw_grams:.1f}g (true 90th at scan GA = {expected_90th_at_scan:.1f}g)")
 
    # --- 5. scan-after-birth rejected; real default curve='marsal' raises (not sourced), doesn't silently substitute ---
    try:
        resolve_efw_ground_truth("nairobi", scan_ga_days=290.0, birth_weight_g=3000.0, birth_ga_days=280.0,
                                  curve="intergrowth")
        raise AssertionError("expected ValueError for scan_ga_days > birth_ga_days")
    except ValueError as e:
        print(f"[5/5a] scan-after-birth correctly rejected: {e}")
    try:
        resolve_efw_ground_truth("rabai", scan_ga_days=200.0, birth_weight_g=3200.0, birth_ga_days=278.0)
        raise AssertionError("expected ReferenceNotSourcedError for the real default curve='marsal'")
    except ReferenceNotSourcedError as e:
        print(f"[5/5b] production default curve='marsal' correctly raises (not yet sourced, no silent substitution): {e}")
 
    print("\n[smoke] ground_truth.py OK")
 
 
if __name__ == "__main__":
    _smoke_test()