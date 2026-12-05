import numpy as np

from qsrnd.eval.controls import make_validation_clients
from qsrnd.fl.server import fit_standardizer, run_federated_training
from qsrnd.models.quantile_model import QuantileLinearModel, pinball_loss


def test_fit_standardizer_matches_centralized_train_data():
    clients = make_validation_clients(n_clients=5, n_epochs_per_client=30, seed=0)
    std = fit_standardizer(clients)
    all_train = np.concatenate([c.split("train")[0] for c in clients])
    assert np.allclose(std.mean, all_train.mean(axis=0), atol=1e-8)


def test_run_federated_training_reduces_loss_vs_zero_weights():
    clients = make_validation_clients(n_clients=8, n_epochs_per_client=40, signal_strength=0.9, seed=0)
    model = QuantileLinearModel(0.05, 0.95, lr=0.1)
    result = run_federated_training(clients, model, n_rounds=15, n_local_epochs=20, seed=0)

    from qsrnd.models.quantile_model import QuantileWeights
    zero_w = QuantileWeights.zeros(clients[0].features.shape[1])

    all_X = np.concatenate([result.standardizer.transform(c.split("train")[0]) for c in clients])
    all_y = np.concatenate([c.split("train")[1] for c in clients])

    lo0, hi0 = model.predict(zero_w, all_X)
    lo1, hi1 = model.predict(result.weights, all_X)
    loss0 = pinball_loss(all_y, lo0, 0.05) + pinball_loss(all_y, hi0, 0.95)
    loss1 = pinball_loss(all_y, lo1, 0.05) + pinball_loss(all_y, hi1, 0.95)
    assert loss1 < loss0


def test_run_federated_training_all_clients_participate_at_zero_dropout():
    clients = make_validation_clients(n_clients=6, n_epochs_per_client=20, seed=0)
    model = QuantileLinearModel(0.1, 0.9)
    result = run_federated_training(clients, model, n_rounds=5, dropout_rate=0.0, seed=0)
    assert all(rl.n_participants == 6 for rl in result.round_logs)


def test_run_federated_training_respects_min_participants_at_high_dropout():
    clients = make_validation_clients(n_clients=6, n_epochs_per_client=20, seed=0)
    model = QuantileLinearModel(0.1, 0.9)
    result = run_federated_training(
        clients, model, n_rounds=5, dropout_rate=0.95, seed=0, min_participants=2,
    )
    assert all(rl.n_participants >= 2 for rl in result.round_logs)


def test_run_federated_training_rejects_mismatched_feature_dims():
    clients = make_validation_clients(n_clients=3, n_epochs_per_client=20, seed=0)
    clients[1].features = clients[1].features[:, :-1]  # corrupt one client's dimensionality
    model = QuantileLinearModel(0.1, 0.9)
    import pytest
    with pytest.raises(ValueError):
        run_federated_training(clients, model, n_rounds=1)


def test_run_federated_training_deterministic_given_seed():
    clients = make_validation_clients(n_clients=5, n_epochs_per_client=20, seed=0)
    model = QuantileLinearModel(0.1, 0.9)
    r1 = run_federated_training(clients, model, n_rounds=5, dropout_rate=0.3, seed=99)
    r2 = run_federated_training(clients, model, n_rounds=5, dropout_rate=0.3, seed=99)
    assert np.array_equal(r1.weights.w_lo, r2.weights.w_lo)
    assert np.array_equal(r1.weights.w_hi, r2.weights.w_hi)
