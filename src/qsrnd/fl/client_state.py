"""One federated client's local training step, isolated from orchestration
so it can be unit-tested without a server loop."""
from __future__ import annotations

from qsrnd.data.client import Client
from qsrnd.models.quantile_model import QuantileLinearModel, QuantileWeights
from qsrnd.models.standardizer import Standardizer


def local_train_round(
    client: Client,
    global_weights: QuantileWeights,
    model: QuantileLinearModel,
    standardizer: Standardizer,
    *,
    n_local_epochs: int,
) -> tuple[QuantileWeights, int]:
    """Runs local gradient steps starting from global_weights on this
    client's TRAIN split only (never calib/test - enforced by construction
    since `client.split("train")` is the only split read here).

    Returns (new_weights, n_train_samples) - the sample count is needed by
    the server for the weighted FedAvg average.
    """
    X_train, y_train = client.split("train")
    Xs = standardizer.transform(X_train)
    new_weights = model.local_update(global_weights, Xs, y_train, n_epochs=n_local_epochs)
    return new_weights, len(X_train)
