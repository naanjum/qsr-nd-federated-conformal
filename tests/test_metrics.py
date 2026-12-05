import numpy as np
import pytest

from qsrnd.eval.metrics import (
    accuracy,
    auroc,
    brier_score,
    classification_metrics,
    expected_calibration_error,
    precision_recall_f1,
)


def test_auroc_perfect_and_degenerate():
    y = np.array([0, 0, 1, 1], dtype=bool)
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    # Only one class present -> undefined -> nan, not a crash.
    assert np.isnan(auroc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])))


def test_precision_recall_f1_known():
    y = np.array([1, 1, 0, 0], dtype=bool)
    pred = np.array([1, 0, 1, 0], dtype=bool)  # 1 TP, 1 FP, 1 FN, 1 TN
    p, r, f1 = precision_recall_f1(y, pred)
    assert p == pytest.approx(0.5)
    assert r == pytest.approx(0.5)
    assert f1 == pytest.approx(0.5)
    assert accuracy(y, pred) == pytest.approx(0.5)


def test_brier_known():
    y = np.array([1, 0])
    # (0.75-1)^2 + (0.25-0)^2 = 0.0625 + 0.0625 -> mean 0.0625.
    assert brier_score(y, np.array([0.75, 0.25])) == pytest.approx(0.0625)


def test_ece_perfectly_calibrated_is_zero():
    # Scores exactly equal to outcomes -> zero calibration error.
    y = np.array([0, 0, 1, 1], dtype=bool)
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0]), n_bins=10) == pytest.approx(0.0)


def test_ece_detects_miscalibration():
    # Confident-but-wrong scores -> large ECE near 1.
    y = np.array([0, 0, 0, 0], dtype=bool)
    ece = expected_calibration_error(y, np.full(4, 0.95), n_bins=10)
    assert ece == pytest.approx(0.95, abs=1e-6)


def test_classification_metrics_bundle():
    rng = np.random.default_rng(0)
    y = rng.random(300) < 0.4
    score = np.clip(0.6 * y + 0.4 * rng.random(300), 0, 1)
    m = classification_metrics(y, score, threshold=0.5)
    assert 0.5 <= m.auroc <= 1.0        # informative score beats chance
    assert 0.0 <= m.ece <= 1.0
    assert 0.0 <= m.brier <= 1.0
    assert not np.isnan(m.f1)
