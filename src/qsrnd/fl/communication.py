"""
Bandwidth-capped calibration reporting.

A client with a full calibration set can send every residual to the server
for exact global-quantile computation. A bandwidth cap forces it to
compress: instead of n_local raw residuals, it sends `cap` evenly-spaced
empirical-quantile markers, each implicitly representing 1/cap of its local
probability mass. The server pools markers from all clients into a single
weighted sample and computes the global quantile from that.

This is a fixed-size uniform-quantile sketch: the simplest thing that lets
the communication/accuracy tradeoff be measured at all. A full t-digest
(variable-resolution, denser near the tails) is a drop-in replacement behind
the same `WeightedSample` interface and would improve accuracy per byte -
noted here as the direct extension, not implemented, so the codebase does
not claim more than it delivers.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class WeightedSample:
    """A pooled, weighted sample of residual values. Exact residual lists are
    just the special case where every weight equals 1."""
    values: np.ndarray
    weights: np.ndarray  # same length as values, sums to n_total across all contributing clients

    @staticmethod
    def concat(samples: list[WeightedSample]) -> WeightedSample:
        return WeightedSample(
            values=np.concatenate([s.values for s in samples]),
            weights=np.concatenate([s.weights for s in samples]),
        )


def full_report(residuals: np.ndarray) -> WeightedSample:
    """No bandwidth cap: every residual sent with unit weight."""
    return WeightedSample(residuals.copy(), np.ones(len(residuals)))


def capped_report(residuals: np.ndarray, cap: int) -> WeightedSample:
    """
    Compress `residuals` to at most `cap` quantile markers.

    If len(residuals) <= cap, sends them uncompressed (no point compressing
    something already under the budget). Otherwise takes `cap` evenly spaced
    empirical quantiles and assigns each a weight of n_local / cap, so the
    marker set still represents the correct total probability mass at this
    client for downstream weighted aggregation.
    """
    n = len(residuals)
    if n == 0:
        return WeightedSample(np.zeros(0), np.zeros(0))
    if cap <= 0:
        raise ValueError("cap must be positive")
    if n <= cap:
        return full_report(residuals)
    probs = (np.arange(cap) + 0.5) / cap
    markers = np.quantile(residuals, probs)
    weights = np.full(cap, n / cap)
    return WeightedSample(markers, weights)


def weighted_quantile(sample: WeightedSample, q: float) -> float:
    """Quantile of a weighted sample via the standard weighted-empirical-CDF
    interpolation (sort by value, quantile = first value whose cumulative
    weight fraction reaches q)."""
    if len(sample.values) == 0:
        raise ValueError("cannot take a quantile of an empty sample")
    order = np.argsort(sample.values)
    v = sample.values[order]
    w = sample.weights[order]
    cum = np.cumsum(w)
    total = cum[-1]
    if total <= 0:
        raise ValueError("weighted sample has non-positive total weight")
    target = q * total
    idx = int(np.searchsorted(cum, target, side="left"))
    idx = min(idx, len(v) - 1)
    return float(v[idx])
