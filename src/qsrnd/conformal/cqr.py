"""
Conformalized Quantile Regression (CQR), split-conformal variant.

Standard CQR (Romano, Patterson & Candes 2019) conformity score for a raw
quantile-regression interval [lo(x), hi(x)]:

    score(x, y) = max(lo(x) - y, y - hi(x))

A positive score means y fell outside the raw interval on that side; a
negative score means the raw interval already covered y with margin. Taking
the (1-alpha)-adjusted empirical quantile of scores over a held-out
calibration set and widening both interval edges by that amount gives a
finite-sample marginal coverage guarantee under exchangeability - which is
exactly the assumption federation puts under strain, and exactly what the
evaluation harness (qsrnd.eval.coverage) checks empirically rather than
takes on faith.
"""
from __future__ import annotations

import numpy as np

from qsrnd.fl.communication import WeightedSample, weighted_quantile
from qsrnd.models.quantile_model import QuantileLinearModel, QuantileWeights
from qsrnd.models.standardizer import Standardizer


def conformity_scores(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.maximum(lo - y, y - hi)


def finite_sample_quantile_level(n_eff: float, alpha: float) -> float:
    """The (1-alpha) split-conformal correction quantile level, generalized
    to a possibly non-integer effective sample size (relevant once
    calibration reports are compressed to weighted marker sets rather than
    exact counts). Clipped to 1.0: beyond that the guarantee cannot be met
    from too little calibration data, and returning exactly 1.0 (take the
    max score) is the correct degenerate behaviour, not an error."""
    if n_eff <= 0:
        raise ValueError("n_eff must be positive")
    level = np.ceil((n_eff + 1) * (1 - alpha)) / n_eff
    return float(min(level, 1.0))


def client_calibration_report(
    weights: QuantileWeights,
    standardizer: Standardizer,
    model: QuantileLinearModel,
    X_calib: np.ndarray,
    y_calib: np.ndarray,
    *,
    comm_cap: int | None,
) -> WeightedSample:
    """What ONE client sends to the server for global conformal calibration:
    a (possibly bandwidth-compressed) weighted sample of its local
    conformity scores, computed with the GLOBAL model - never raw data,
    never labels."""
    from qsrnd.fl.communication import capped_report, full_report

    if len(X_calib) == 0:
        return WeightedSample(np.zeros(0), np.zeros(0))
    Xs = standardizer.transform(X_calib)
    lo, hi = model.predict(weights, Xs)
    scores = conformity_scores(lo, hi, y_calib)
    if comm_cap is None:
        return full_report(scores)
    return capped_report(scores, comm_cap)


def global_conformal_qhat(reports: list[WeightedSample], alpha: float) -> float:
    """Pools per-client calibration reports and returns the single global
    q-hat by which raw intervals are widened."""
    pooled = WeightedSample.concat(reports)
    if len(pooled.values) == 0:
        raise ValueError("no calibration data available to compute q-hat")
    n_eff = pooled.weights.sum()
    level = finite_sample_quantile_level(n_eff, alpha)
    return weighted_quantile(pooled, level)


def conformal_predict(
    weights: QuantileWeights,
    standardizer: Standardizer,
    model: QuantileLinearModel,
    X: np.ndarray,
    qhat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Final, conformally-calibrated prediction interval, clipped to the
    valid burden range [0, 1] AFTER widening - clipping before would let a
    raw interval already at the boundary silently absorb some of the
    conformal widening instead of extending outward as the guarantee
    requires."""
    Xs = standardizer.transform(X)
    lo, hi = model.predict(weights, Xs)
    lo_c = np.clip(lo - qhat, 0.0, 1.0)
    hi_c = np.clip(hi + qhat, 0.0, 1.0)
    return lo_c, hi_c
