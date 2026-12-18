"""
parses train/val/test manifest CSVs into subject-indexed records.

Manifest CSV schema (required columns):
    video_path   -- path to this sweep's processed frames (.npz primary, .mp4
                    fallback -- see frame_source.py)
    patient_id   -- true-person identifier (matches the base {PATIENT_ID}
                    prefix used in {PATIENT_ID}_sweep_{NNN} filenames). Used
                    for leakage-safe train/val/test splitting only (see
                    splits.py) -- a real person can have multiple exams
                    (visits) at different gestational ages, so patient_id is
                    NOT the grouping key for training examples; exam_id is.
    exam_id      -- per-visit identifier, distinct from patient_id (they're
                    equal for a person with only one exam). ga_days/efw_grams
                    are patient-level facts WITHIN one exam_id, not across a
                    person's whole patient_id history.
    site         -- exactly one of KNOWN_CENTERS below (lowercase, must match
                    splits.py's expected site vocabulary exactly). Read from
                    the CSV's `site` column but kept on SweepRecord/
                    SubjectRecord as `.center`, for continuity with the rest
                    of this module and its downstream consumers.
    ga_days      -- gestational age in days AT THIS SCAN (the GA training label)
    efw_grams    -- estimated fetal weight in grams, ALREADY RESOLVED per site
                    (biometry-derived for barcelona; Marsal-back-calculated
                    from birth weight for rabai) -- this module does NOT
                    perform that resolution; ground_truth.py (not yet built)
                    is where that logic belongs. For now, efw_grams must
                    already be the final, correct value in the CSV.

Optional columns (accepted, not yet consumed downstream since ground_truth.py
doesn't exist yet -- forward-compatible placeholders):
    birth_weight_g, birth_ga_days

One row per SWEEP (per video), not per exam -- an exam with 8 sweeps has 8
rows, with patient_id/exam_id/site/ga_days/efw_grams IDENTICAL across all of
that exam's rows (they're exam-level facts, not sweep-level ones).
`group_by_patient` enforces this at the exam_id level: it raises if an exam's
rows disagree, rather than silently averaging over a likely data-entry error.
It deliberately does NOT require ga_days/efw_grams to agree across a whole
patient_id's history -- a person's different exams/visits legitimately have
different GA/EFW.

Run the synthetic smoke test:  ``python -m src.data.manifest``
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional

import pandas as pd

REQUIRED_COLUMNS = {"video_path", "ga_days", "efw_grams", "site", "patient_id", "exam_id"}
OPTIONAL_COLUMNS = {"birth_weight_g", "birth_ga_days"}
KNOWN_CENTERS = {"barcelona", "rabai"}


def trimester(ga_days: float) -> str:
    """1st < 98 days, 2nd 98-195 days, 3rd >= 196 days (if/elif/else, not
    integer-range logic, per the locked convention)."""
    if ga_days < 98:
        return "1st"
    elif ga_days <= 195:
        return "2nd"
    else:
        return "3rd"


@dataclass
class SweepRecord:
    video_path: str
    patient_id: str
    exam_id: str
    center: str
    ga_days: float
    efw_grams: float
    birth_weight_g: Optional[float] = None
    birth_ga_days: Optional[float] = None

    @property
    def trimester(self) -> str:
        """Always derived from ga_days -- never stored independently, so it
        can never silently disagree with it."""
        return trimester(self.ga_days)


@dataclass
class SubjectRecord:
    """One per exam (visit), not one per true person -- see module docstring.
    patient_id is carried through for cross-referencing/leakage purposes only;
    the grouping/consistency key is exam_id."""
    patient_id: str
    exam_id: str
    center: str
    ga_days: float
    efw_grams: float
    sweeps: List[SweepRecord]
    birth_weight_g: Optional[float] = None
    birth_ga_days: Optional[float] = None


def parse_manifest(csv_path: str) -> List[SweepRecord]:
    df = pd.read_csv(csv_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"manifest missing required column(s): {missing}")

    records = []
    for _, row in df.iterrows():
        records.append(SweepRecord(
            video_path=str(row["video_path"]),
            patient_id=str(row["patient_id"]),
            exam_id=str(row["exam_id"]),
            center=str(row["site"]),
            ga_days=float(row["ga_days"]),
            efw_grams=float(row["efw_grams"]),
            birth_weight_g=(float(row["birth_weight_g"])
                            if "birth_weight_g" in df.columns and pd.notna(row["birth_weight_g"]) else None),
            birth_ga_days=(float(row["birth_ga_days"])
                          if "birth_ga_days" in df.columns and pd.notna(row["birth_ga_days"]) else None),
        ))
    return records


def group_by_patient(records: List[SweepRecord]) -> List[SubjectRecord]:
    """One SubjectRecord per exam_id (visit), holding all that exam's
    SweepRecords. Validates center/ga_days/efw_grams are consistent WITHIN
    one exam_id (they should be identical -- same scan session) -- catches
    manifest data-entry errors early rather than silently averaging over
    them later. Deliberately does NOT require consistency across a whole
    patient_id's history: a real person can have multiple exams at
    different gestational ages, and patient_id is only used for leakage-safe
    splitting (see splits.py), not as the training-example grouping key.
    """
    by_exam: Dict[str, List[SweepRecord]] = defaultdict(list)
    for r in records:
        by_exam[r.exam_id].append(r)

    subjects = []
    for eid, sweeps in by_exam.items():
        patient_ids = {s.patient_id for s in sweeps}
        centers = {s.center for s in sweeps}
        if len(patient_ids) > 1:
            raise ValueError(f"exam {eid!r} has inconsistent patient_id across sweeps: {patient_ids}")
        if len(centers) > 1:
            raise ValueError(f"exam {eid!r} has inconsistent center across sweeps: {centers}")

        # NaN-safe: plain set() treats every NaN as distinct from every other
        # (nan != nan), which would falsely flag an exam with a legitimately
        # missing efw_grams on every sweep as "inconsistent". Only real,
        # differing values count as a conflict.
        ga_values = {s.ga_days for s in sweeps if not math.isnan(s.ga_days)}
        if len(ga_values) > 1:
            raise ValueError(f"exam {eid!r} has inconsistent ga_days across sweeps: {ga_values}")
        efw_values = {s.efw_grams for s in sweeps if not math.isnan(s.efw_grams)}
        if len(efw_values) > 1:
            raise ValueError(f"exam {eid!r} has inconsistent efw_grams across sweeps: {efw_values}")

        s0 = sweeps[0]
        # Prefer an actual value over NaN if any sweep in the group has one
        # (falls back to s0's own value - NaN - only when the whole group is).
        ga_days = next(iter(ga_values)) if ga_values else s0.ga_days
        efw_grams = next(iter(efw_values)) if efw_values else s0.efw_grams
        subjects.append(SubjectRecord(
            patient_id=s0.patient_id, exam_id=eid, center=s0.center, ga_days=ga_days, efw_grams=efw_grams,
            sweeps=sweeps, birth_weight_g=s0.birth_weight_g, birth_ga_days=s0.birth_ga_days,
        ))
    return subjects


def subjects_df_from_records(subjects: List[SubjectRecord]) -> pd.DataFrame:
    """Bridge to `training/splits.py`, which expects a plain `patient_id,
    site` DataFrame at the TRUE-PERSON level for its leakage-safe split
    decision. `subjects` here is one-per-exam_id, so a person with multiple
    exams appears multiple times -- deduped by patient_id before returning,
    since splits.py's own validation hard-rejects duplicate patient_ids (by
    design, for its own leakage check) and the split decision is meant to
    stay at the person level regardless of how many exams they have."""
    df = pd.DataFrame([{"patient_id": s.patient_id, "site": s.center} for s in subjects])
    return df.drop_duplicates("patient_id").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Validator -- run this on a real manifest before attempting to train on it     #
# --------------------------------------------------------------------------- #
def validate_manifest(csv_path: str) -> Dict:
    """Parses + checks a manifest CSV and prints a human-readable summary
    (row/patient/site/trimester counts, any consistency errors). Returns the
    summary dict too, for scripted use. Does not touch video_path's actual
    files -- this only validates the CSV's own structure and internal
    consistency, not whether the referenced frame files exist/load.
    """
    print(f"Validating manifest: {csv_path}")
    records = parse_manifest(csv_path)
    print(f"  {len(records)} sweep rows parsed OK (all required columns present)")

    unknown_centers = {r.center for r in records} - KNOWN_CENTERS
    if unknown_centers:
        print(f"  WARNING: unrecognized center value(s) {unknown_centers}; "
              f"expected exactly one of {KNOWN_CENTERS} (case-sensitive)")

    subjects = group_by_patient(records)   # raises on any within-exam inconsistency
    n_true_patients = len({s.patient_id for s in subjects})
    print(f"  {len(subjects)} exams (training subjects) across {n_true_patients} unique patients, "
          f"no within-exam inconsistencies found")

    by_center: Dict[str, int] = defaultdict(int)
    by_trimester: Dict[str, int] = defaultdict(int)
    sweeps_per_exam = []
    for s in subjects:
        by_center[s.center] += 1
        by_trimester[trimester(s.ga_days)] += 1
        sweeps_per_exam.append(len(s.sweeps))

    print(f"  Exams by center: {dict(by_center)}")
    print(f"  Exams by trimester: {dict(by_trimester)}")
    print(f"  Sweeps per exam: min={min(sweeps_per_exam)} "
          f"max={max(sweeps_per_exam)} mean={sum(sweeps_per_exam)/len(sweeps_per_exam):.1f}")

    return {
        "n_sweeps": len(records), "n_exams": len(subjects), "n_patients": n_true_patients,
        "by_center": dict(by_center), "by_trimester": dict(by_trimester),
        "sweeps_per_patient_min": min(sweeps_per_exam),
        "sweeps_per_patient_max": max(sweeps_per_exam),
        "unknown_centers": sorted(unknown_centers),
    }


# --------------------------------------------------------------------------- #
# Synthetic-data smoke test                                                     #
# --------------------------------------------------------------------------- #
def _smoke_test() -> None:
    import os
    import shutil
    import tempfile

    tmp_dir = tempfile.mkdtemp(prefix="manifest_smoke_")
    rows = [
        {"video_path": "p1_s1.npz", "patient_id": "p1", "exam_id": "p1", "site": "barcelona", "ga_days": 140.0, "efw_grams": 950.0},
        {"video_path": "p1_s2.npz", "patient_id": "p1", "exam_id": "p1", "site": "barcelona", "ga_days": 140.0, "efw_grams": 950.0},
        {"video_path": "p2_s1.npz", "patient_id": "p2", "exam_id": "p2", "site": "rabai", "ga_days": 260.0, "efw_grams": 3200.0,
         "birth_weight_g": 3400.0, "birth_ga_days": 280.0},
        {"video_path": "p3_s1.npz", "patient_id": "p3", "exam_id": "p3", "site": "barcelona", "ga_days": 90.0, "efw_grams": 300.0},
        # p4: same true person, TWO exams (visits) at different GA/EFW - the
        # real Rabai scenario (multiple clinical visits under one patient_id).
        {"video_path": "p4_examA_s1.npz", "patient_id": "p4", "exam_id": "p4_examA", "site": "rabai", "ga_days": 150.0, "efw_grams": 500.0},
        {"video_path": "p4_examB_s1.npz", "patient_id": "p4", "exam_id": "p4_examB", "site": "rabai", "ga_days": 220.0, "efw_grams": 1800.0},
        # p5: one exam, two sweeps, BOTH with a missing (NaN) efw_grams - the
        # real bug found against actual videos.csv data: plain set() treats
        # every NaN as distinct from every other, so this must NOT raise.
        {"video_path": "p5_s1.npz", "patient_id": "p5", "exam_id": "p5", "site": "barcelona", "ga_days": 170.0, "efw_grams": ""},
        {"video_path": "p5_s2.npz", "patient_id": "p5", "exam_id": "p5", "site": "barcelona", "ga_days": 170.0, "efw_grams": ""},
    ]
    csv_path = os.path.join(tmp_dir, "manifest.csv")
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # --- 1. parse_manifest -> group_by_patient -> subjects_df_from_records ---
    records = parse_manifest(csv_path)
    assert len(records) == 8
    subjects = group_by_patient(records)
    assert len(subjects) == 6, "one SubjectRecord per exam_id: p1,p2,p3,p4_examA,p4_examB,p5"
    p1 = next(s for s in subjects if s.exam_id == "p1")
    assert len(p1.sweeps) == 2
    p2 = next(s for s in subjects if s.exam_id == "p2")
    assert p2.birth_weight_g == 3400.0 and p2.birth_ga_days == 280.0
    p3 = next(s for s in subjects if s.exam_id == "p3")
    assert p3.birth_weight_g is None, "optional columns must be None when absent for a given row"
    subj_df = subjects_df_from_records(subjects)
    assert set(subj_df.columns) == {"patient_id", "site"}
    assert len(subj_df) == 5, "deduped to one row per TRUE patient (p1,p2,p3,p4,p5), not per exam"
    print(f"[1/5] manifest chain OK: {len(records)} sweeps -> {len(subjects)} exams -> "
          f"{len(subj_df)} deduped patients; optional columns correctly None when absent")

    # --- 2. multi-exam-per-patient: p4's two visits must NOT raise, and must
    #        stay as two distinct SubjectRecords with their own GA/EFW ---
    p4_examA = next(s for s in subjects if s.exam_id == "p4_examA")
    p4_examB = next(s for s in subjects if s.exam_id == "p4_examB")
    assert p4_examA.patient_id == p4_examB.patient_id == "p4"
    assert p4_examA.ga_days == 150.0 and p4_examA.efw_grams == 500.0
    assert p4_examB.ga_days == 220.0 and p4_examB.efw_grams == 1800.0
    print("[2/5] same patient, two exams at different GA/EFW: correctly kept as two "
          "separate subjects (not raised, not conflated)")

    # --- 2b. NaN-safe consistency: p5's two sweeps both have a missing
    #         efw_grams - must NOT raise (real bug found against real data) ---
    p5 = next(s for s in subjects if s.exam_id == "p5")
    assert math.isnan(p5.efw_grams), "p5 has no efw_grams anywhere in its group - should stay NaN, not raise"
    assert p5.ga_days == 170.0
    print("[2b/5] exam with all-NaN efw_grams across its sweeps: correctly NOT flagged as inconsistent")

    # --- 3. inconsistent-WITHIN-exam data validation (still must raise) ---
    bad_records = records + [SweepRecord("bad.npz", "p1", "p1", "barcelona", 999.0, 950.0)]
    try:
        group_by_patient(bad_records)
        raise AssertionError("expected ValueError for inconsistent ga_days within one exam_id")
    except ValueError as e:
        print(f"[3/5] inconsistent within-exam data correctly rejected: {e}")

    # --- 4. trimester boundary exactness ---
    assert trimester(97) == "1st" and trimester(98) == "2nd"
    assert trimester(195) == "2nd" and trimester(196) == "3rd"
    print("[4/5] trimester boundaries exact: 97->1st, 98->2nd, 195->2nd, 196->3rd")

    # --- 5. validate_manifest: summary correctness + missing-column detection ---
    summary = validate_manifest(csv_path)
    assert summary["n_sweeps"] == 8 and summary["n_exams"] == 6 and summary["n_patients"] == 5
    assert summary["by_center"] == {"barcelona": 3, "rabai": 3}
    # p1=140(2nd) p2=260(3rd) p3=90(1st) p4_examA=150(2nd) p4_examB=220(3rd) p5=170(2nd)
    assert summary["by_trimester"] == {"2nd": 3, "3rd": 2, "1st": 1}

    bad_csv = os.path.join(tmp_dir, "bad_manifest.csv")
    pd.DataFrame([{"video_path": "x.npz", "ga_days": 100.0}]).to_csv(bad_csv, index=False)   # missing columns
    try:
        validate_manifest(bad_csv)
        raise AssertionError("expected ValueError for missing required columns")
    except ValueError as e:
        print(f"[5/5] validate_manifest correctly rejects missing columns: {e}")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print("\n[smoke] manifest.py OK")


if __name__ == "__main__":
    _smoke_test()