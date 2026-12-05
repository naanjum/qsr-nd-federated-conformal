import numpy as np

from qsrnd.data.synthetic import N_FEATURES, make_synthetic_clients


def test_make_synthetic_clients_shapes():
    clients = make_synthetic_clients(n_clients=5, n_epochs_per_client=20, windows_per_epoch=10, seed=0)
    assert len(clients) == 5
    for c in clients:
        assert c.features.shape == (20, N_FEATURES)
        assert c.true_burden.shape == (20,)
        assert np.all((c.true_burden >= 0) & (c.true_burden <= 1))
        assert np.isfinite(c.features).all()


def test_make_synthetic_clients_deterministic_given_seed():
    a = make_synthetic_clients(n_clients=3, n_epochs_per_client=10, seed=7)
    b = make_synthetic_clients(n_clients=3, n_epochs_per_client=10, seed=7)
    for ca, cb in zip(a, b):
        assert np.array_equal(ca.features, cb.features)
        assert np.array_equal(ca.true_burden, cb.true_burden)


def test_make_synthetic_clients_different_seeds_differ():
    a = make_synthetic_clients(n_clients=3, n_epochs_per_client=10, seed=1)
    b = make_synthetic_clients(n_clients=3, n_epochs_per_client=10, seed=2)
    assert not np.array_equal(a[0].true_burden, b[0].true_burden)


def test_signal_strength_controls_feature_informativeness():
    """The property the coverage-validation harness depends on: at high
    signal_strength, the 'fraction flagged AF' feature should correlate
    strongly with true burden; at signal_strength near 0 it should not."""
    high = make_synthetic_clients(
        n_clients=1, n_epochs_per_client=300, windows_per_epoch=30,
        signal_strength=0.97, seed=0,
    )[0]
    low = make_synthetic_clients(
        n_clients=1, n_epochs_per_client=300, windows_per_epoch=30,
        signal_strength=0.02, seed=0,
    )[0]
    frac_flagged_col = 5
    corr_high = np.corrcoef(high.features[:, frac_flagged_col], high.true_burden)[0, 1]
    corr_low = np.corrcoef(low.features[:, frac_flagged_col], low.true_burden)[0, 1]
    assert corr_high > 0.7
    assert abs(corr_low) < 0.3
