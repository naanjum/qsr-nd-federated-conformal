"""
Federated feature standardization.

Standardizing each client on ITS OWN mean/std would bake per-client scale
differences into the features the shared model sees, silently defeating
federation. Centralizing raw data to compute a global mean/std would violate
the privacy premise. So this computes the global mean/std the same way
FedAvg computes anything else: each client sends only (sum, sum_of_squares,
count) - not raw data - and the server aggregates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ClientMoments:
    client_id: str
    n: int
    sum_: np.ndarray
    sumsq: np.ndarray

    @staticmethod
    def from_data(client_id: str, X: np.ndarray) -> ClientMoments:
        return ClientMoments(client_id, len(X), X.sum(axis=0), (X ** 2).sum(axis=0))


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    @staticmethod
    def from_client_moments(moments: list[ClientMoments], *, eps: float = 1e-8) -> Standardizer:
        n_total = sum(m.n for m in moments)
        if n_total == 0:
            raise ValueError("cannot standardize with zero total samples")
        sum_total = sum(m.sum_ for m in moments)
        sumsq_total = sum(m.sumsq for m in moments)
        mean = sum_total / n_total
        var = sumsq_total / n_total - mean ** 2
        var = np.maximum(var, 0.0)  # numerical guard against tiny negative variance
        std = np.sqrt(var) + eps
        return Standardizer(mean, std)
