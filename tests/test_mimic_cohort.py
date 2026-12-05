"""Known-answer tests for MIMIC-IV cohort/label extraction, on small synthetic
tables that mimic the real MIMIC-IV column layout (no network, no PhysioNet
account needed). Verifies the ICD matching rules and leakage-safe structure."""
import numpy as np
import pandas as pd
import pytest

from qsrnd.data.mimic_cohort import (
    association_table,
    build_cohort,
    is_af_code,
    is_ischemic_stroke_code,
)


def test_af_code_matching():
    assert is_af_code("42731", 9)
    assert not is_af_code("4271", 9)        # other arrhythmia, not AF
    assert is_af_code("I48", 10)
    assert is_af_code("I4891", 10)
    assert is_af_code("I48.0", 10)          # tolerant of a dotted code
    assert not is_af_code("I489", 9)        # wrong version


def test_ischemic_stroke_code_matching():
    assert is_ischemic_stroke_code("43401", 9)   # 434.x1 with infarction
    assert is_ischemic_stroke_code("43311", 9)   # 433.x1 with infarction
    assert is_ischemic_stroke_code("436", 9)
    assert not is_ischemic_stroke_code("43400", 9)  # fifth digit 0 = without infarction
    assert not is_ischemic_stroke_code("4340", 9)   # 4-digit, no infarction modifier
    assert is_ischemic_stroke_code("I63", 10)
    assert is_ischemic_stroke_code("I639", 10)
    assert not is_ischemic_stroke_code("I61", 10)   # haemorrhagic, excluded


def _frames():
    diagnoses = pd.DataFrame([
        {"subject_id": 1, "icd_code": "42731", "icd_version": 9, "seq_num": 1},   # AF primary
        {"subject_id": 1, "icd_code": "I639", "icd_version": 10, "seq_num": 2},    # stroke secondary
        {"subject_id": 2, "icd_code": "I4891", "icd_version": 10, "seq_num": 3},   # AF secondary only
        {"subject_id": 3, "icd_code": "4019", "icd_version": 9, "seq_num": 1},     # hypertension, neither
    ])
    admissions = pd.DataFrame([
        {"subject_id": 1, "hospital_expire_flag": 1},
        {"subject_id": 2, "hospital_expire_flag": 0},
        {"subject_id": 3, "hospital_expire_flag": 0},
    ])
    patients = pd.DataFrame([
        {"subject_id": 1, "dod": "2180-01-01"},
        {"subject_id": 2, "dod": None},
        {"subject_id": 3, "dod": None},
    ])
    return diagnoses, admissions, patients


def test_build_cohort_primary_only_vs_any_position():
    diagnoses, admissions, patients = _frames()

    primary = build_cohort(diagnoses, admissions, patients, primary_only=True).set_index("subject_id")
    # Subject 1: AF is primary -> af True; stroke only secondary -> excluded under primary_only.
    assert primary.loc[1, "af"]
    assert not primary.loc[1, "ischemic_stroke"]
    # Subject 2: AF only secondary -> excluded under primary_only.
    assert not primary.loc[2, "af"]
    assert primary.loc[1, "died_in_hospital"]
    assert primary.loc[1, "has_dod"]
    assert not primary.loc[2, "died_in_hospital"]

    any_pos = build_cohort(diagnoses, admissions, patients, primary_only=False).set_index("subject_id")
    # Without the primary restriction, the secondary codes now count.
    assert any_pos.loc[1, "ischemic_stroke"]
    assert any_pos.loc[2, "af"]
    assert not any_pos.loc[3, "af"] and not any_pos.loc[3, "ischemic_stroke"]


def test_build_cohort_subject_restriction_and_missing_columns():
    diagnoses, admissions, patients = _frames()
    # Restrict the cohort to a subject subset (e.g. those with an ECG).
    sub = build_cohort(diagnoses, admissions, patients, subjects=[1, 3])
    assert set(sub["subject_id"]) == {1, 3}
    with pytest.raises(ValueError):
        build_cohort(diagnoses.drop(columns=["icd_code"]), admissions, patients)


def test_association_table_shape_and_counts():
    diagnoses, admissions, patients = _frames()
    cohort = build_cohort(diagnoses, admissions, patients, primary_only=False)
    # A flag that fires exactly for the AF subjects, aligned to cohort rows.
    flag = cohort["af"].to_numpy()
    tab = association_table(cohort, flag, "ischemic_stroke")
    assert tab.shape == (2, 2)
    assert tab.to_numpy().sum() == len(cohort)
    with pytest.raises(ValueError):
        association_table(cohort, np.array([True]), "ischemic_stroke")
    with pytest.raises(ValueError):
        association_table(cohort, flag, "not_a_column")
