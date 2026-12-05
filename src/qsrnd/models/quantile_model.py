"""
Linear pinball-loss quantile regression, trained by gradient descent.

Deliberately linear rather than a tree ensemble: FedAvg averages PARAMETERS
across clients, and averaging tree ensembles has no principled meaning
(averaging split thresholds from different trees does not produce a sensible
tree). Averaging linear weight vectors does. This is the standard reason FL
research defaults to (generalized) linear or neural models rather than
boosted trees - the model family has to be one FedAvg is actually valid for.

Two independently-parameterized quantile heads (tau_lo, tau_hi) are trained
jointly; conformalized quantile regression (qsrnd.conformal.cqr) then
corrects their raw coverage using held-out residuals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _add_bias(X: np.ndarray) -> np.ndarray:
    return np.hstack([np.ones((len(X), 1)), X])


def pinball_loss(y: np.ndarray, y_hat: np.ndarray, tau: float) -> float:
    diff = y - y_hat
    return float(np.mean(np.maximum(tau * diff, (tau - 1) * diff)))


def pinball_grad_w(X: np.ndarray, y: np.ndarray, y_hat: np.ndarray, tau: float) -> np.ndarray:
    """Subgradient of mean pinball loss w.r.t. the linear weights (incl. bias
    column already in X)."""
    diff = y - y_hat
    # d/dyhat pinball = -tau if diff>0 else (1-tau); chain rule through
    # y_hat = X @ w gives d/dw = -sign_term * X, averaged over the batch.
    sign_term = np.where(diff > 0, tau, tau - 1)
    return -(X * sign_term[:, None]).mean(axis=0)


@dataclass
class QuantileWeights:
    w_lo: np.ndarray
    w_hi: np.ndarray

    @staticmethod
    def zeros(n_features: int) -> QuantileWeights:
        return QuantileWeights(np.zeros(n_features + 1), np.zeros(n_features + 1))

    def average(self, others: list[QuantileWeights], weights: np.ndarray) -> QuantileWeights:
        """Weighted average of self and others by `weights` (must sum to 1,
        same order as [self, *others])."""
        all_w = [self, *others]
        w_lo = sum(cw.w_lo * wt for cw, wt in zip(all_w, weights))
        w_hi = sum(cw.w_hi * wt for cw, wt in zip(all_w, weights))
        return QuantileWeights(w_lo, w_hi)


class QuantileLinearModel:
    """Stateless functional core: weights live in QuantileWeights, this class
    just implements predict/local-update given a weights object, so the FL
    server can own and pass weights explicitly rather than the model owning
    mutable state that would be easy to leak between clients by accident."""

    def __init__(self, tau_lo: float, tau_hi: float, lr: float = 0.05, l2: float = 1e-3):
        self.tau_lo = tau_lo
        self.tau_hi = tau_hi
        self.lr = lr
        self.l2 = l2

    def predict(self, weights: QuantileWeights, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xb = _add_bias(X)
        lo = Xb @ weights.w_lo
        hi = Xb @ weights.w_hi
        # Enforce lo <= hi at prediction time; crossing quantiles are a known
        # artifact of independently-fit pinball heads and must not silently
        # produce an inverted (and therefore meaningless) interval.
        lo_fixed = np.minimum(lo, hi)
        hi_fixed = np.maximum(lo, hi)
        return lo_fixed, hi_fixed

    def local_update(
        self,
        weights: QuantileWeights,
        X: np.ndarray,
        y: np.ndarray,
        *,
        n_epochs: int = 20,
    ) -> QuantileWeights:
        """One local-training round starting from the given (global) weights.
        Returns NEW weights; does not mutate the input."""
        Xb = _add_bias(X)
        w_lo = weights.w_lo.copy()
        w_hi = weights.w_hi.copy()
        n = len(X)
        if n == 0:
            return QuantileWeights(w_lo, w_hi)
        for _ in range(n_epochs):
            yhat_lo = Xb @ w_lo
            g_lo = pinball_grad_w(Xb, y, yhat_lo, self.tau_lo) + self.l2 * w_lo
            w_lo = w_lo - self.lr * g_lo

            yhat_hi = Xb @ w_hi
            g_hi = pinball_grad_w(Xb, y, yhat_hi, self.tau_hi) + self.l2 * w_hi
            w_hi = w_hi - self.lr * g_hi
        return QuantileWeights(w_lo, w_hi)
