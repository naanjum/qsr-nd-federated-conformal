import pytest

from qsrnd.data.factory import build_clients


def test_build_clients_synthetic():
    config = {"data": {"n_clients": 4, "n_epochs_per_client": 20, "seed": 0}}
    clients = build_clients("synthetic", config)
    assert len(clients) == 4
    assert clients[0].n_epochs == 20


def test_build_clients_unknown_source_raises():
    with pytest.raises(ValueError):
        build_clients("nonexistent", {})
