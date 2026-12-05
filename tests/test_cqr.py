import numpy as np
import pytest

from qsrnd.conformal.cqr import (
    client_calibration_report,
    conformal_predict,
    conformity_scores,
    finite_sample_quantile_level,
    global_conformal_qhat,
)
from qsrnd.fl.communication import WeightedSample
from qsrnd.models.quantile_model import QuantileLinearModel, QuantileWeights
from qsrnd.models.standardizer import ClientMoments, Standardizer


def test_conformity_scores_zero_when_y_inside_interval():
    lo, hi, y = np.array([0.0]), np.array([1.0]), np.array([0.5])
    assert conformity_scores(lo, hi, y)[0] == -0.5  # negative = margin inside


def test_conformity_scores_positive_when_y_outside_interval():
    lo, hi, y = np.array([0.0]), np.array([1.0]), np.array([1.5])
    assert conformity_scores(lo, hi, y)[0] == 0.5


def test_finite_sample_quantile_level_known_case():
    # n=99, alpha=0.1 -> ceil(100*0.9)/99 = 90/99
    level = finite_sample_quantile_level(99, 0.1)
    assert np.isclose(level, 90 / 99)


def test_finite_sample_quantile_level_clips_at_one():
    level = finite_sample_quantile_level(3, 0.5)  # ceil(4*0.5)/3 = 2/3 < 1, fine
    assert level <= 1.0
    level2 = finite_sample_quantile_level(2, 0.01)  # ceil(3*0.99)/2 = 3/2 > 1 -> clipped
    assert level2 == 1.0


def test_finite_sample_quantile_level_rejects_nonpositive_n():
    with pytest.raises(ValueError):
        finite_sample_quantile_level(0, 0.1)


def test_global_conformal_qhat_matches_manual_split_conformal_no_compression():
    """Reference case: a single client, no compression, no dropout. q-hat
    must equal the textbook split-conformal quantile of the raw scores."""
    scores = np.array([0.1, 0.3, 0.2, 0.9, 0.05, 0.4, 0.15, 0.6, 0.25, 0.5])
    n = len(scores)
    alpha = 0.2
    expected_level = np.ceil((n + 1) * (1 - alpha)) / n
    expected = np.quantile(scores, min(expected_level, 1.0), method="lower")

    report = WeightedSample(scores.copy(), np.ones(n))
    qhat = global_conformal_qhat([report], alpha)
    assert np.isclose(qhat, expected, atol=1e-9)


def test_global_conformal_qhat_raises_on_no_data():
    with pytest.raises(ValueError):
        global_conformal_qhat([WeightedSample(np.zeros(0), np.zeros(0))], 0.1)


def test_conformal_predict_widens_interval_and_clips_to_unit_range():
    model = QuantileLinearModel(0.1, 0.9)
    w = QuantileWeights.zeros(1)
    std = Standardizer.from_client_moments([ClientMoments.from_data("C", np.array([[0.0], [1.0]]))])
    X = np.array([[0.0]])
    lo0, hi0 = model.predict(w, std.transform(X))
    lo1, hi1 = conformal_predict(w, std, model, X, qhat=0.3)
    assert lo1[0] <= lo0[0] or np.isclose(lo1[0], 0.0)
    assert hi1[0] >= hi0[0] or np.isclose(hi1[0], 1.0)
    assert (lo1 >= 0).all() and (hi1 <= 1).all()


def test_client_calibration_report_empty_client_returns_empty_sample():
    model = QuantileLinearModel(0.1, 0.9)
    w = QuantileWeights.zeros(1)
    std = Standardizer.from_client_moments([ClientMoments.from_data("C", np.array([[0.0], [1.0]]))])
    report = client_calibration_report(w, std, model, np.zeros((0, 1)), np.zeros(0), comm_cap=None)
    assert len(report.values) == 0
