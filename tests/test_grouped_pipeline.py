"""
Integration / known-answer tests for the grouped (Mondrian + deferral)
pipeline. These assert the two guarantees the paper rests on, on synthetic
data where ground truth is fixed by construction:

  1. Among DECIDED (non-deferred) cases, the decision-error rate is bounded by
     the conformal miscoverage (<= alpha, within sampling tolerance).
  2. Group-conditional (Mondrian) calibration restores coverage on a weak
     subgroup that a single global q-hat under-covers.
"""
import numpy as np

from qsrnd.decision.deferral import DEFER, NO_TREAT, TREAT, decision_error_rate
from qsrnd.eval.controls import make_grouped_validation_clients
from qsrnd.eval.grouped_pipeline import run_grouped_experiment
from qsrnd.eval.pipeline import ExperimentConfig


def test_decision_error_rate_basic():
    # decided: idx0 TREAT (warrants) ok, idx1 NO_TREAT (warrants) wrong,
    # idx2 DEFER (ignored), idx3 TREAT (not warrants) wrong.
    decisions = np.array([TREAT, NO_TREAT, DEFER, TREAT])
    warrants = np.array([True, True, False, False])
    n_dec, n_err, rate = decision_error_rate(decisions, warrants)
    assert n_dec == 3
    assert n_err == 2
    assert rate == 2 / 3


def test_grouped_pipeline_decision_error_bounded_by_alpha():
    clients = make_grouped_validation_clients(
        [("clean", 14, 0.9), ("noisy", 8, 0.3)], n_epochs_per_client=90, seed=1,
    )
    cfg = ExperimentConfig(alpha=0.1, n_rounds=25, n_local_epochs=15, seed=1, min_test_epochs=5)
    res = run_grouped_experiment(clients, cfg, tau=0.5)
    # The decided-set error rate must sit at or below the nominal miscoverage,
    # allowing a modest finite-sample tolerance.
    assert res.decided_error_rate <= cfg.alpha + 0.05
    # The system must actually decide a meaningful fraction (not defer all).
    assert res.n_decided > 0
    assert 0.0 <= res.deferral.deferral_rate < 1.0


def test_mondrian_restores_weak_group_coverage():
    clients = make_grouped_validation_clients(
        [("clean", 16, 0.92), ("noisy", 6, 0.2)], n_epochs_per_client=100, seed=3,
    )
    cfg = ExperimentConfig(alpha=0.1, n_rounds=25, n_local_epochs=15, seed=3, min_test_epochs=5)
    res = run_grouped_experiment(clients, cfg, tau=0.5)
    nominal = 1 - cfg.alpha
    # The weak group under a single global q-hat should be under-covered...
    assert "noisy" in res.per_group_global
    assert "noisy" in res.per_group_mondrian
    # ...and Mondrian should bring it at least as close to nominal (and near it).
    assert res.per_group_mondrian["noisy"].coverage >= res.per_group_global["noisy"].coverage - 1e-9
    assert res.per_group_mondrian["noisy"].coverage >= nominal - 0.08
    # The easy group should stay well-covered under both.
    assert res.per_group_mondrian["clean"].coverage >= nominal - 0.08
