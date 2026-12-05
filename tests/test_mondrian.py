import numpy as np
import pytest

from qsrnd.conformal.mondrian import MondrianCalibration, fit_mondrian_qhats
from qsrnd.fl.communication import WeightedSample, full_report


def test_fit_mondrian_qhats_per_group_known_values():
    # Group A conformity scores all 0.5, group B all 0.1 (n=100 each).
    reports = {
        "A": [full_report(np.full(100, 0.5))],
        "B": [full_report(np.full(100, 0.1))],
    }
    cal = fit_mondrian_qhats(reports, alpha=0.1)
    assert cal.group_qhats["A"] == pytest.approx(0.5)
    assert cal.group_qhats["B"] == pytest.approx(0.1)
    # Pooled global is dominated by the larger-score mass at this quantile.
    assert cal.global_qhat == pytest.approx(0.5)
    assert cal.fallback_groups == ()


def test_qhat_for_routing_and_fallback():
    reports = {"A": [full_report(np.full(50, 0.3))]}
    cal = fit_mondrian_qhats(reports, alpha=0.1, known_groups=["A", "C"])
    assert cal.qhat_for("A") == pytest.approx(cal.group_qhats["A"])
    # Declared-but-absent group C falls back to global.
    assert "C" in cal.fallback_groups
    assert cal.qhat_for("C") == pytest.approx(cal.global_qhat)
    # Unknown group and ungrouped (None) both use the global q-hat.
    assert cal.qhat_for("ZZZ") == pytest.approx(cal.global_qhat)
    assert cal.qhat_for(None) == pytest.approx(cal.global_qhat)


def test_empty_group_report_list_is_fallback_not_crash():
    reports = {"A": [full_report(np.full(40, 0.2))], "B": [WeightedSample(np.zeros(0), np.zeros(0))]}
    cal = fit_mondrian_qhats(reports, alpha=0.1)
    assert "B" in cal.fallback_groups
    assert "A" in cal.group_qhats


def test_no_calibration_data_at_all_raises():
    with pytest.raises(ValueError):
        fit_mondrian_qhats({"A": [WeightedSample(np.zeros(0), np.zeros(0))]}, alpha=0.1)
    with pytest.raises(ValueError):
        fit_mondrian_qhats({}, alpha=0.1)


def test_mondrian_calibration_is_plain_dataclass():
    cal = MondrianCalibration(group_qhats={"g": 0.2}, global_qhat=0.3, fallback_groups=())
    assert cal.qhat_for("g") == 0.2
    assert cal.qhat_for("other") == 0.3
