import numpy as np

from qsrnd.models.standardizer import ClientMoments, Standardizer


def test_federated_standardizer_matches_centralized():
    rng = np.random.default_rng(0)
    client_data = [rng.normal(5, 2, size=(40, 3)) for _ in range(4)]
    moments = [ClientMoments.from_data(f"C{i}", X) for i, X in enumerate(client_data)]
    std = Standardizer.from_client_moments(moments)

    centralized = np.concatenate(client_data)
    assert np.allclose(std.mean, centralized.mean(axis=0), atol=1e-8)
    assert np.allclose(std.std, centralized.std(axis=0), atol=1e-6)


def test_standardizer_transform_produces_zero_mean_unit_var_on_source_data():
    rng = np.random.default_rng(1)
    X = rng.normal(10, 3, size=(500, 2))
    moments = [ClientMoments.from_data("C0", X)]
    std = Standardizer.from_client_moments(moments)
    Xs = std.transform(X)
    assert np.allclose(Xs.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(Xs.std(axis=0), 1, atol=1e-3)


def test_standardizer_handles_zero_variance_feature_without_dividing_by_zero():
    X = np.column_stack([np.full(20, 3.0), np.arange(20, dtype=float)])
    moments = [ClientMoments.from_data("C0", X)]
    std = Standardizer.from_client_moments(moments)
    Xs = std.transform(X)
    assert np.isfinite(Xs).all()
