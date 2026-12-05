import numpy as np

from qsrnd.eval.coverage import (
    clopper_pearson_ci,
    covered,
    evaluate_coverage,
    interval_width,
    per_client_coverage,
    simultaneous_coverage_ci,
    worst_client_coverage,
)


def test_covered_basic():
    y = np.array([0.5, 1.5, -0.5])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([1.0, 1.0, 1.0])
    assert np.array_equal(covered(y, lo, hi), [True, False, False])


def test_interval_width_basic():
    assert np.array_equal(interval_width(np.array([0.0]), np.array([0.5])), [0.5])


def test_clopper_pearson_ci_full_coverage_gives_ci_high_one():
    _lo, hi = clopper_pearson_ci(10, 10)
    assert hi == 1.0


def test_clopper_pearson_ci_zero_coverage_gives_ci_low_zero():
    lo, _hi = clopper_pearson_ci(0, 10)
    assert lo == 0.0


def test_clopper_pearson_ci_contains_point_estimate():
    lo, hi = clopper_pearson_ci(45, 100)
    assert lo <= 0.45 <= hi


def test_clopper_pearson_ci_zero_total_returns_nan():
    lo, hi = clopper_pearson_ci(0, 0)
    assert np.isnan(lo) and np.isnan(hi)


def test_evaluate_coverage_basic():
    y = np.array([0.5, 0.5, 1.5, 1.5])
    lo = np.zeros(4)
    hi = np.ones(4)
    res = evaluate_coverage(y, lo, hi)
    assert res.n == 4
    assert res.n_covered == 2
    assert res.coverage == 0.5
    assert res.mean_width == 1.0


def test_per_client_coverage_excludes_small_clients():
    y = np.array([0.5] * 10 + [0.5] * 2)
    lo = np.zeros(12)
    hi = np.ones(12)
    ids = np.array(["A"] * 10 + ["B"] * 2)
    res = per_client_coverage(y, lo, hi, ids, min_test_epochs=5)
    assert "A" in res and "B" not in res


def test_worst_client_coverage_picks_minimum():
    from qsrnd.eval.coverage import CoverageResult
    per_client = {
        "A": CoverageResult(10, 9, 0.9, 0.5, 0.5, 0.95),
        "B": CoverageResult(10, 5, 0.5, 0.5, 0.2, 0.8),
    }
    worst_id, worst_cov = worst_client_coverage(per_client)
    assert worst_id == "B"
    assert worst_cov == 0.5


def test_worst_client_coverage_empty_dict():
    worst_id, worst_cov = worst_client_coverage({})
    assert worst_id is None and np.isnan(worst_cov)


def test_simultaneous_coverage_ci_is_wider_than_unadjusted():
    reports = [(45, 50), (46, 50), (44, 50)]
    sim_cis = simultaneous_coverage_ci(reports, confidence=0.95)
    unadjusted = [clopper_pearson_ci(nc, nt, confidence=0.95) for nc, nt in reports]
    for (sim_lo, sim_hi), (u_lo, u_hi) in zip(sim_cis, unadjusted):
        assert sim_hi - sim_lo >= u_hi - u_lo


def test_simultaneous_coverage_ci_empty_input():
    assert simultaneous_coverage_ci([]) == []
