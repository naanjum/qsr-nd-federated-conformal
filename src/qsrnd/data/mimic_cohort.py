"""
MIMIC-IV cohort and outcome-label extraction (the real-outcome validation arm).

This module turns MIMIC-IV hospital tables into a subject-level table of
AF / ischaemic-stroke / mortality labels, which the trained flag is then
*associated* with. It is pure pandas over already-downloaded tables: it does
NOT touch the network and needs no PhysioNet login (the download is a separate,
user-run step - see HOW_TO_RUN). Every function here is unit-tested on small
synthetic frames so the cohort logic is verified without the real data.

HONEST SCOPE AND CAVEATS (these go verbatim into the paper's limitations):
  * ICD codes are BILLING diagnoses for an encounter, not timestamped to a
    physiological index event, so this supports an ASSOCIATION claim (the flag
    relates to coded downstream outcomes), never lead-time or causation.
  * ICD validity is imperfect: in chart-review studies ischaemic-stroke codes
    confirmed ~94% overall but only ~73% for AF-attributed stroke, and
    primary-position codes are far more reliable than secondary ones
    (~97% vs ~84%). `primary_only=True` trades recall for precision
    accordingly, and is the recommended setting for the headline analysis.
  * MIMIC-IV-ECG is 10 s 12-lead ECGs, so this validates AF *detection* and its
    association with outcomes, NOT AF *burden* (which needs long recordings).

Standard codes (MIMIC stores ICD without the dot; `icd_version` is 9 or 10):
  AF:               ICD-9 42731;            ICD-10 I48*
  ischaemic stroke: ICD-9 433x1/434x1/436;  ICD-10 I63*
  in-hospital death: admissions.hospital_expire_flag == 1
  death date:        patients.dod (for N-day mortality relative to an index)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def is_af_code(code: str, version: int) -> bool:
    c = str(code).strip().upper().replace(".", "")
    if version == 9:
        return c == "42731"
    if version == 10:
        return c.startswith("I48")
    return False


def is_ischemic_stroke_code(code: str, version: int) -> bool:
    c = str(code).strip().upper().replace(".", "")
    if version == 9:
        # 433.x1 / 434.x1 (fifth digit 1 = "with cerebral infarction"), plus 436.
        if c == "436":
            return True
        return len(c) == 5 and c[:3] in {"433", "434"} and c[-1] == "1"
    if version == 10:
        return c.startswith("I63")
    return False


def _subjects_with(
    diagnoses: pd.DataFrame, predicate, *, primary_only: bool,
) -> set:
    """subject_ids having at least one diagnosis row matching `predicate`.
    With primary_only, restrict to seq_num == 1 (principal diagnosis), which is
    substantially more reliable per the ICD-validity literature."""
    df = diagnoses
    if primary_only and "seq_num" in df.columns:
        df = df[df["seq_num"] == 1]
    if len(df) == 0:
        return set()
    match = df.apply(lambda r: predicate(r["icd_code"], int(r["icd_version"])), axis=1)
    return set(df.loc[match, "subject_id"].unique())


def build_cohort(
    diagnoses_icd: pd.DataFrame,
    admissions: pd.DataFrame,
    patients: pd.DataFrame,
    subjects: list | None = None,
    *,
    primary_only: bool = True,
) -> pd.DataFrame:
    """
    Build a subject-level label table.

    Inputs mirror the MIMIC-IV columns actually used (extra columns are
    ignored, so the real tables can be passed as-is):
      diagnoses_icd: subject_id, icd_code, icd_version[, seq_num]
      admissions:    subject_id, hospital_expire_flag
      patients:      subject_id[, dod]
    ``subjects`` optionally restricts/defines the cohort (e.g. only subjects
    that have an ECG); if None, the union of subjects across the three tables.

    Returns one row per subject with boolean ``af``, ``ischemic_stroke``, and
    ``died_in_hospital`` columns and a ``has_dod`` flag. No ECG features are
    joined here - that is a separate step so label logic can be tested in
    isolation and can never accidentally see a feature.
    """
    for name, df, cols in (
        ("diagnoses_icd", diagnoses_icd, {"subject_id", "icd_code", "icd_version"}),
        ("admissions", admissions, {"subject_id", "hospital_expire_flag"}),
        ("patients", patients, {"subject_id"}),
    ):
        missing = cols - set(df.columns)
        if missing:
            raise ValueError(f"{name} missing required columns: {sorted(missing)}")

    if subjects is None:
        subjects = sorted(
            set(diagnoses_icd["subject_id"])
            | set(admissions["subject_id"])
            | set(patients["subject_id"])
        )
    subjects = list(subjects)

    af_subjects = _subjects_with(diagnoses_icd, is_af_code, primary_only=primary_only)
    stroke_subjects = _subjects_with(diagnoses_icd, is_ischemic_stroke_code, primary_only=primary_only)
    died_subjects = set(
        admissions.loc[admissions["hospital_expire_flag"] == 1, "subject_id"].unique()
    )
    dod_subjects = set()
    if "dod" in patients.columns:
        dod_subjects = set(patients.loc[patients["dod"].notna(), "subject_id"].unique())

    rows = [
        {
            "subject_id": s,
            "af": s in af_subjects,
            "ischemic_stroke": s in stroke_subjects,
            "died_in_hospital": s in died_subjects,
            "has_dod": s in dod_subjects,
        }
        for s in subjects
    ]
    return pd.DataFrame(rows, columns=["subject_id", "af", "ischemic_stroke", "died_in_hospital", "has_dod"])


def association_table(cohort: pd.DataFrame, flag: np.ndarray, outcome: str) -> pd.DataFrame:
    """2x2 contingency of a binary model flag against a cohort outcome column,
    aligned by row order. This is the honest end point of the MIMIC arm: the
    flag's *association* with a real coded outcome, to be reported with an
    odds/risk ratio and CI - never framed as prediction of a timed event."""
    if outcome not in cohort.columns:
        raise ValueError(f"unknown outcome column: {outcome!r}")
    flag = np.asarray(flag, dtype=bool)
    if len(flag) != len(cohort):
        raise ValueError("flag length must match cohort rows")
    y = cohort[outcome].to_numpy(dtype=bool)
    tab = pd.crosstab(
        pd.Series(flag, name="flag"),
        pd.Series(y, name=outcome),
    ).reindex(index=[False, True], columns=[False, True], fill_value=0)
    return tab
