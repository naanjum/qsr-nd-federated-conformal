import numpy as np
import pytest

from qsrnd.decision.net_benefit import (
    decision_curve,
    net_benefit,
    threshold_from_nnt_nnh,
    threshold_odds,
    treat_all_net_benefit,
    treat_none_net_benefit,
)


def test_threshold_odds_basic_and_bounds():
    assert threshold_odds(0.5) == pytest.approx(1.0)
    assert threshold_odds(0.2) == pytest.approx(0.25)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            threshold_odds(bad)


def test_threshold_from_nnt_nnh_equal_is_half():
    # Equal NNT and NNH -> exchange rate 1 -> pt = 0.5.
    assert threshold_from_nnt_nnh(100, 100) == pytest.approx(0.5)


def test_threshold_from_nnt_nnh_monotone_and_harm_weight():
    # Higher NNT (treatment helps fewer) at fixed NNH raises the bar to treat.
    pt_low = threshold_from_nnt_nnh(67, 42)
    pt_high = threshold_from_nnt_nnh(278, 42)
    assert pt_high > pt_low
    # Weighting bleeds as worse than strokes raises the threshold further.
    assert threshold_from_nnt_nnh(67, 42, harm_weight=2.0) > threshold_from_nnt_nnh(67, 42)
    for args in ((0, 42), (67, 0), (-1, 42)):
        with pytest.raises(ValueError):
            threshold_from_nnt_nnh(*args)
    with pytest.raises(ValueError):
        threshold_from_nnt_nnh(67, 42, harm_weight=0.0)


def test_net_benefit_known_values():
    y = np.array([1, 1, 0, 0], dtype=bool)
    treated = np.ones(4, dtype=bool)
    # pt=0.5 -> odds 1: NB = 2/4 - 2/4*1 = 0.
    assert net_benefit(y, treated, 0.5) == pytest.approx(0.0)
    # pt=0.2 -> odds 0.25: NB = 2/4 - 2/4*0.25 = 0.375.
    assert net_benefit(y, treated, 0.2) == pytest.approx(0.375)


def test_net_benefit_empty_is_nan_and_shape_checked():
    assert np.isnan(net_benefit(np.array([], dtype=bool), np.array([], dtype=bool), 0.5))
    with pytest.raises(ValueError):
        net_benefit(np.array([True, False]), np.array([True]), 0.5)


def test_treat_all_and_none_references():
    y = np.array([1, 1, 0, 0], dtype=bool)
    # treat-all at pt=0.5 equals treating everyone: 2/4 - 2/4 = 0.
    assert treat_all_net_benefit(y, 0.5) == pytest.approx(0.0)
    assert treat_none_net_benefit() == 0.0


def test_decision_curve_structure_and_references():
    rng = np.random.default_rng(0)
    y = rng.random(200) < 0.3
    score = np.clip(y * 0.6 + rng.random(200) * 0.4, 0, 1)
    pts = np.linspace(0.05, 0.6, 12)
    curve = decision_curve(y, score, pts)
    assert len(curve) == len(pts)
    for p in curve:
        assert p.nb_treat_none == 0.0
    # A score correlated with the outcome should beat treat-none somewhere.
    assert any(p.nb_model > p.nb_treat_none for p in curve)
    with pytest.raises(ValueError):
        decision_curve(y, score[:10], pts)
