import numpy as np
import pytest

from qsrnd.decision.deferral import (
    DEFER,
    NO_TREAT,
    TREAT,
    defer_decisions,
    point_decisions,
    selective_summary,
)


def test_defer_decisions_three_regimes():
    lo = np.array([0.1, 0.6, 0.2])
    hi = np.array([0.3, 0.9, 0.8])
    d = defer_decisions(lo, hi, tau=0.5)
    # [hi<tau]->NO_TREAT, [lo>tau]->TREAT, [straddle]->DEFER.
    assert list(d) == [NO_TREAT, TREAT, DEFER]


def test_defer_decisions_edges_defer():
    # Interval touching tau on either edge is conservatively a DEFER.
    lo = np.array([0.5, 0.2])
    hi = np.array([0.7, 0.5])
    d = defer_decisions(lo, hi, tau=0.5)
    assert list(d) == [DEFER, DEFER]


def test_defer_decisions_rejects_inverted_interval():
    with pytest.raises(ValueError):
        defer_decisions(np.array([0.6]), np.array([0.4]), tau=0.5)
    with pytest.raises(ValueError):
        defer_decisions(np.array([0.1, 0.2]), np.array([0.3]), tau=0.5)


def test_point_decisions_baseline():
    point = np.array([0.4, 0.5, 0.6])
    assert list(point_decisions(point, tau=0.5)) == [NO_TREAT, TREAT, TREAT]


def test_selective_summary_known_case():
    decisions = np.array([TREAT, NO_TREAT, DEFER, DEFER])
    y_true = np.array([True, False, True, False])
    point = np.array([0.9, 0.1, 0.55, 0.45])
    s = selective_summary(decisions, point, y_true, pt=0.5, tau=0.5)
    assert s.n == 4
    assert s.n_treat == 1
    assert s.n_no_treat == 1
    assert s.n_defer == 2
    assert s.deferral_rate == pytest.approx(0.5)
    # selective: only idx0 treated (TP) -> 1/4 - 0 = 0.25.
    assert s.net_benefit_selective == pytest.approx(0.25)
    # forced (point>=0.5): idx0,idx2 treated, both true -> 2/4 - 0 = 0.5.
    assert s.net_benefit_forced == pytest.approx(0.5)
    # oracle resolves deferred idx2 (true) correctly -> matches forced here.
    assert s.net_benefit_oracle_defer == pytest.approx(0.5)


def test_oracle_defer_never_below_selective():
    # The clinician-resolves-deferred reference is an upper bound on the
    # selective NB by construction (it can only add correctly-treated TPs).
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = 40
        lo = rng.random(n) * 0.6
        hi = lo + rng.random(n) * 0.5
        tau = 0.5
        d = defer_decisions(lo, hi, tau)
        point = (lo + hi) / 2
        y = rng.random(n) < 0.4
        s = selective_summary(d, point, y, pt=0.5, tau=tau)
        assert s.net_benefit_oracle_defer >= s.net_benefit_selective - 1e-9
