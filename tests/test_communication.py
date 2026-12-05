import numpy as np

from qsrnd.fl.communication import (
    WeightedSample,
    capped_report,
    full_report,
    weighted_quantile,
)


def test_full_report_unit_weights():
    r = full_report(np.array([1.0, 2.0, 3.0]))
    assert np.array_equal(r.weights, [1.0, 1.0, 1.0])


def test_capped_report_below_cap_is_uncompressed():
    residuals = np.array([1.0, 2.0, 3.0])
    r = capped_report(residuals, cap=10)
    assert len(r.values) == 3
    assert np.array_equal(r.weights, [1.0, 1.0, 1.0])


def test_capped_report_above_cap_compresses_and_preserves_total_mass():
    rng = np.random.default_rng(0)
    residuals = rng.normal(size=1000)
    r = capped_report(residuals, cap=20)
    assert len(r.values) == 20
    assert np.isclose(r.weights.sum(), 1000)


def test_capped_report_empty_input():
    r = capped_report(np.zeros(0), cap=10)
    assert len(r.values) == 0


def test_weighted_quantile_matches_unweighted_numpy_quantile_approximately():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    sample = WeightedSample(x, np.ones(len(x)))
    for q in [0.1, 0.5, 0.9, 0.95]:
        wq = weighted_quantile(sample, q)
        npq = np.quantile(x, q)
        assert abs(wq - npq) < 0.05  # interpolation-convention tolerance


def test_weighted_quantile_extreme_quantiles():
    sample = WeightedSample(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0]))
    assert weighted_quantile(sample, 0.0) == 1.0
    assert weighted_quantile(sample, 1.0) == 3.0


def test_weighted_quantile_respects_unequal_weights():
    # value 1.0 has 10x the weight of value 100.0 -> median should be near 1.0
    sample = WeightedSample(np.array([1.0, 100.0]), np.array([10.0, 1.0]))
    assert weighted_quantile(sample, 0.5) == 1.0


def test_concat_pools_multiple_client_reports():
    a = full_report(np.array([1.0, 2.0]))
    b = full_report(np.array([3.0]))
    pooled = WeightedSample.concat([a, b])
    assert len(pooled.values) == 3
    assert pooled.weights.sum() == 3
