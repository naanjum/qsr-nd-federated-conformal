"""
Integration test: the full federated-train -> federated-conformal-calibrate
-> evaluate loop, on synthetic data with known ground truth. This is the
automated version of the manual instrument-validation discipline used
earlier in this project for the channel diagnostic: before any AFDB result
is trusted, the pipeline must hit its nominal coverage target here, where
the answer is known by construction.
"""
import numpy as np

from qsrnd.eval.controls import make_validation_clients
from qsrnd.eval.coverage import clopper_pearson_ci
from qsrnd.eval.pipeline import ExperimentConfig, run_experiment


def test_baseline_coverage_near_nominal_no_dropout_no_compression():
    clients = make_validation_clients(
        n_clients=25, n_epochs_per_client=80, windows_per_epoch=25,
        signal_strength=0.85, seed=0,
    )
    config = ExperimentConfig(alpha=0.1, n_rounds=25, n_local_epochs=25, seed=0)
    result = run_experiment(clients, config)

    ci_lo, ci_hi = clopper_pearson_ci(result.marginal.n_covered, result.marginal.n)
    assert ci_lo <= 0.90 <= ci_hi, (
        f"nominal 0.90 coverage outside empirical CI [{ci_lo:.3f}, {ci_hi:.3f}] "
        f"(observed {result.marginal.coverage:.3f} over n={result.marginal.n})"
    )


def test_coverage_holds_regardless_of_model_quality_conformal_guarantee():
    """The defining conformal-prediction property: marginal coverage should
    sit near nominal EVEN when the underlying regressor is uninformative
    (signal_strength near 0). Width, not coverage, is what should degrade."""
    low_signal_clients = make_validation_clients(
        n_clients=25, n_epochs_per_client=80, windows_per_epoch=25,
        signal_strength=0.02, seed=1,
    )
    config = ExperimentConfig(alpha=0.1, n_rounds=25, n_local_epochs=25, seed=0)
    result = run_experiment(low_signal_clients, config)
    ci_lo, ci_hi = clopper_pearson_ci(result.marginal.n_covered, result.marginal.n)
    assert ci_lo <= 0.90 <= ci_hi


def test_width_shrinks_with_higher_signal_strength():
    high = make_validation_clients(n_clients=20, n_epochs_per_client=60,
                                   windows_per_epoch=25, signal_strength=0.95, seed=2)
    low = make_validation_clients(n_clients=20, n_epochs_per_client=60,
                                  windows_per_epoch=25, signal_strength=0.05, seed=2)
    config = ExperimentConfig(alpha=0.1, n_rounds=20, n_local_epochs=25, seed=0)
    r_high = run_experiment(high, config)
    r_low = run_experiment(low, config)
    assert r_high.marginal.mean_width < r_low.marginal.mean_width


def test_pipeline_runs_under_dropout_and_bandwidth_cap_without_crashing():
    clients = make_validation_clients(n_clients=20, n_epochs_per_client=50, seed=0)
    config = ExperimentConfig(
        alpha=0.1, n_rounds=15, n_local_epochs=15,
        dropout_rate=0.4, comm_cap=5, seed=0,
    )
    result = run_experiment(clients, config)
    assert np.isfinite(result.qhat)
    assert 0 <= result.marginal.coverage <= 1
    assert result.n_calib_clients_participated <= result.n_calib_clients_total


def test_pipeline_deterministic_given_seed():
    clients = make_validation_clients(n_clients=10, n_epochs_per_client=40, seed=0)
    config = ExperimentConfig(n_rounds=10, n_local_epochs=10, dropout_rate=0.3, seed=7)
    r1 = run_experiment(clients, config)
    r2 = run_experiment(clients, config)
    assert r1.qhat == r2.qhat
    assert r1.marginal.coverage == r2.marginal.coverage


def test_worst_client_coverage_is_the_minimum_of_per_client_rates():
    """worst_client_coverage must be exactly the minimum coverage rate among
    the per-client results actually reported (not compared to marginal
    coverage, which pools a possibly different set of test points - see
    docstring on qsrnd.eval.coverage.per_client_coverage's min_test_epochs
    exclusion)."""
    clients = make_validation_clients(n_clients=25, n_epochs_per_client=60, seed=3)
    config = ExperimentConfig(n_rounds=15, n_local_epochs=15, seed=0)
    result = run_experiment(clients, config)
    if result.worst_client_id is not None:
        assert 0 <= result.worst_client_coverage <= 1
        expected_min = min(r.coverage for r in result.per_client.values())
        assert result.worst_client_coverage == expected_min
