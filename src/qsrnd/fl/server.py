"""
FedAvg orchestration for the burden quantile model, with per-round client
dropout.

Feature standardization statistics are aggregated federatedly ONCE before
training starts (each client contributes only sum/sum-of-squares/count, per
qsrnd.models.standardizer) rather than every round: local feature
distributions are assumed stationary over the course of training, which is
the standard simplifying assumption in FL systems work and is stated here
explicitly rather than left implicit.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from qsrnd.data.client import Client
from qsrnd.fl.client_state import local_train_round
from qsrnd.fl.dropout import round_participation_mask
from qsrnd.models.quantile_model import QuantileLinearModel, QuantileWeights
from qsrnd.models.standardizer import ClientMoments, Standardizer
from qsrnd.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RoundLog:
    round_idx: int
    n_participants: int
    participant_ids: list[str] = field(default_factory=list)


@dataclass
class FederatedTrainingResult:
    weights: QuantileWeights
    standardizer: Standardizer
    round_logs: list[RoundLog]


def fit_standardizer(clients: list[Client]) -> Standardizer:
    moments = [ClientMoments.from_data(c.client_id, c.split("train")[0]) for c in clients]
    return Standardizer.from_client_moments(moments)


def run_federated_training(
    clients: list[Client],
    model: QuantileLinearModel,
    *,
    n_rounds: int = 30,
    n_local_epochs: int = 20,
    dropout_rate: float = 0.0,
    seed: int = 0,
    min_participants: int = 2,
) -> FederatedTrainingResult:
    if not clients:
        raise ValueError("run_federated_training received an empty client list")
    n_features = clients[0].features.shape[1]
    if any(c.features.shape[1] != n_features for c in clients):
        raise ValueError("all clients must share the same feature dimensionality")

    standardizer = fit_standardizer(clients)
    weights = QuantileWeights.zeros(n_features)
    client_ids = [c.client_id for c in clients]
    by_id = {c.client_id: c for c in clients}
    round_logs = []

    for r in range(n_rounds):
        mask = round_participation_mask(
            client_ids, r, dropout_rate, seed=seed, min_participants=min_participants,
        )
        participants = [cid for cid, m in zip(client_ids, mask) if m]
        if not participants:
            round_logs.append(RoundLog(r, 0, []))
            continue

        updates, sample_counts = [], []
        for cid in participants:
            c = by_id[cid]
            if len(c.split("train")[0]) == 0:
                continue
            new_w, n = local_train_round(c, weights, model, standardizer, n_local_epochs=n_local_epochs)
            updates.append(new_w)
            sample_counts.append(n)

        if updates:
            total = sum(sample_counts)
            fed_weights = np.array(sample_counts) / total
            weights = updates[0].average(updates[1:], fed_weights)

        round_logs.append(RoundLog(r, len(participants), participants))
        logger.debug("round %d: %d/%d clients participated", r, len(participants), len(clients))

    return FederatedTrainingResult(weights, standardizer, round_logs)
