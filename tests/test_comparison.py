"""Integration tests for the baselines + comparison harness on small synthetic
cohorts. Assert the conformal coverage guarantee holds for every method, and
that net-benefit deferral escalates better cases than the matched-budget
fixed-width rule (lower decided-set error at the same deferral rate)."""

from qsrnd.eval.baselines import COLLECTORS
from qsrnd.eval.comparison import compare_deferral_rules, compare_models
from qsrnd.eval.controls import make_validation_clients
from qsrnd.eval.pipeline import ExperimentConfig


def _clients():
    return make_validation_clients(n_clients=20, n_epochs_per_client=80, signal_strength=0.6, seed=0)


def test_all_methods_run_and_cover_near_nominal():
    cfg = ExperimentConfig(alpha=0.1, n_rounds=20, n_local_epochs=15, seed=0)
    rows = compare_models(_clients(), cfg, tau=0.5)
    assert {r.method for r in rows} == set(COLLECTORS)
    for r in rows:
        # Split conformal should hold marginal coverage near nominal for every
        # method (bad models widen, they do not undercover).
        assert 0.82 <= r.coverage <= 0.98, (r.method, r.coverage)
        assert 0.0 <= r.ece <= 1.0
        assert r.mean_width > 0


def test_federation_cost_is_modest():
    cfg = ExperimentConfig(alpha=0.1, n_rounds=20, n_local_epochs=15, seed=0)
    rows = {r.method: r for r in compare_models(_clients(), cfg, tau=0.5)}
    # Federating should not blow up interval width vs the centralized linear
    # model it mirrors (the price of federation should be small).
    assert rows["federated"].mean_width <= rows["centralized_linear"].mean_width * 1.6


def test_net_benefit_deferral_beats_fixed_width_at_matched_budget():
    cfg = ExperimentConfig(alpha=0.1, n_rounds=20, n_local_epochs=15, seed=0)
    pred = COLLECTORS["federated"](_clients(), cfg)
    rows = {r.rule: r for r in compare_deferral_rules(pred, tau=0.5)}
    nb, fw, forced = rows["net_benefit"], rows["fixed_width"], rows["forced"]
    # Matched abstention budget (within rounding of the quantile tie-breaks).
    assert abs(nb.deferral_rate - fw.deferral_rate) <= 0.08
    # The whole point: at the same budget, net-benefit escalates the genuinely
    # ambiguous cases, so its decided-set error is no worse (and usually lower).
    assert nb.decided_error_rate <= fw.decided_error_rate + 1e-9
    # Deferring at all should cut decided-error vs forcing every call.
    assert nb.decided_error_rate <= forced.decided_error_rate + 1e-9
