import numpy as np
import pytest

from qsrnd.data.client import build_clients_from_arrays


def test_build_clients_from_arrays_basic():
    feats = [np.random.default_rng(0).normal(size=(30, 4)) for _ in range(3)]
    burdens = [np.random.default_rng(0).random(30) for _ in range(3)]
    clients = build_clients_from_arrays(["A", "B", "C"], feats, burdens)
    assert len(clients) == 3
    for c in clients:
        assert c.n_epochs == 30
        X_train, _y_train = c.split("train")
        X_calib, _y_calib = c.split("calib")
        X_test, _y_test = c.split("test")
        assert len(X_train) + len(X_calib) + len(X_test) == 30


def test_build_clients_from_arrays_mismatched_length_raises():
    feats = [np.zeros((10, 3))]
    burdens = [np.zeros(9)]
    with pytest.raises(ValueError):
        build_clients_from_arrays(["A"], feats, burdens)


def test_client_split_indices_are_subject_disjoint_by_construction():
    feats = [np.zeros((30, 2))]
    burdens = [np.zeros(30)]
    c = build_clients_from_arrays(["A"], feats, burdens)[0]
    assert len(set(c.train_idx) & set(c.calib_idx)) == 0
    assert len(set(c.train_idx) & set(c.test_idx)) == 0
    assert len(set(c.calib_idx) & set(c.test_idx)) == 0
