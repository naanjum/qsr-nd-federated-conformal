import numpy as np

from qsrnd.models.quantile_model import (
    QuantileLinearModel,
    QuantileWeights,
    pinball_loss,
)


def test_predict_enforces_lo_leq_hi():
    model = QuantileLinearModel(0.1, 0.9)
    # Deliberately construct crossed weights (hi predicts lower than lo).
    w = QuantileWeights(w_lo=np.array([0.0, 5.0]), w_hi=np.array([0.0, -5.0]))
    X = np.array([[1.0], [2.0]])
    lo, hi = model.predict(w, X)
    assert np.all(lo <= hi)


def test_local_update_reduces_pinball_loss_on_linearly_related_data():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.uniform(0, 1, size=(n, 1))
    y = np.clip(0.5 * X[:, 0] + rng.normal(0, 0.02, n), 0, 1)

    model = QuantileLinearModel(tau_lo=0.1, tau_hi=0.9, lr=0.2, l2=0.0)
    w0 = QuantileWeights.zeros(1)
    lo0, hi0 = model.predict(w0, X)
    loss0 = pinball_loss(y, lo0, 0.1) + pinball_loss(y, hi0, 0.9)

    w1 = model.local_update(w0, X, y, n_epochs=200)
    lo1, hi1 = model.predict(w1, X)
    loss1 = pinball_loss(y, lo1, 0.1) + pinball_loss(y, hi1, 0.9)

    assert loss1 < loss0


def test_local_update_on_empty_data_returns_unchanged_weights():
    model = QuantileLinearModel(0.1, 0.9)
    w0 = QuantileWeights(w_lo=np.array([1.0, 2.0]), w_hi=np.array([3.0, 4.0]))
    w1 = model.local_update(w0, np.zeros((0, 1)), np.zeros(0))
    assert np.array_equal(w1.w_lo, w0.w_lo)
    assert np.array_equal(w1.w_hi, w0.w_hi)


def test_average_weighted_average_is_correct():
    w1 = QuantileWeights(np.array([1.0, 1.0]), np.array([2.0, 2.0]))
    w2 = QuantileWeights(np.array([3.0, 3.0]), np.array([4.0, 4.0]))
    avg = w1.average([w2], weights=np.array([0.25, 0.75]))
    assert np.allclose(avg.w_lo, [2.5, 2.5])
    assert np.allclose(avg.w_hi, [3.5, 3.5])


def test_local_update_does_not_mutate_input_weights():
    model = QuantileLinearModel(0.1, 0.9, lr=0.5)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 2)), rng.random(20)
    w0 = QuantileWeights.zeros(2)
    w0_copy_lo = w0.w_lo.copy()
    model.local_update(w0, X, y, n_epochs=5)
    assert np.array_equal(w0.w_lo, w0_copy_lo)  # original untouched
