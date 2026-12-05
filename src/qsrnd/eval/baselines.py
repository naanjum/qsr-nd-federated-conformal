"""
Baseline methods for the comparison, all producing the SAME output shape as the
federated conformal system - a calibrated prediction interval [lo, hi] on AF
burden over the pooled held-out test epochs - so every method is scored by the
identical metric suite (coverage, width, AUROC, ECE, net benefit, deferral).

The baselines are chosen to ISOLATE the cost of each design choice, not to be
strawmen:

  * centralized-linear  : the exact same linear quantile model + split conformal,
                          but trained on POOLED data with no federation. The gap
                          to the federated system is the price of federation
                          (dropout, bandwidth-capped calibration) - which should
                          be small if the system works.
  * centralized-gbm     : a nonlinear gradient-boosted quantile regressor
                          (sklearn), centrally trained + conformalized. The gap
                          to centralized-linear is the price of the linearity
                          that FedAvg validity forces on us - an honest upper
                          reference on what a nonlinear model could add if
                          federation were not required.

The deep raw-signal baselines (InceptionTime, MiniRocket, 1D-CNN, Transformer)
are deliberately NOT here: they consume raw ECG, not the RR-feature vectors, so
they belong in the real-data (AFDB/MIMIC) pipeline on a machine with the signals
downloaded, not in this feature-space comparison. Claiming them here on
features we do not have would be exactly the kind of unearned result this
project refuses to produce.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsrnd.conformal.cqr import (
    conformal_predict,
    conformity_scores,
    global_conformal_qhat,
)
from qsrnd.data.client import Client
from qsrnd.eval.pipeline import ExperimentConfig
from qsrnd.fl.communication import full_report
from qsrnd.models.quantile_model import QuantileLinearModel, QuantileWeights
from qsrnd.models.standardizer import ClientMoments, Standardizer


@dataclass
class MethodPrediction:
    """Aligned test-set predictions for one method."""
    lo: np.ndarray
    hi: np.ndarray
    y: np.ndarray
    point: np.ndarray  # midpoint point-estimate of burden


def _pool(clients: list[Client], split: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for c in clients:
        X, y = c.split(split)
        if len(X):
            xs.append(X)
            ys.append(y)
    return np.concatenate(xs), np.concatenate(ys)


def _predict_order(clients: list[Client]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Concatenated test y and the per-client test feature blocks, in a fixed
    order so every method's arrays line up for paired comparison."""
    blocks, ys = [], []
    for c in clients:
        X, y = c.split("test")
        if len(X):
            blocks.append(X)
            ys.append(y)
    return np.concatenate(ys), blocks


def _finish(lo: np.ndarray, hi: np.ndarray, y: np.ndarray) -> MethodPrediction:
    lo = np.clip(np.minimum(lo, hi), 0.0, 1.0)
    hi = np.clip(np.maximum(lo, hi), 0.0, 1.0)
    return MethodPrediction(lo=lo, hi=hi, y=y, point=(lo + hi) / 2.0)


def collect_centralized_linear(clients: list[Client], config: ExperimentConfig) -> MethodPrediction:
    tau_lo, tau_hi = config.alpha / 2, 1 - config.alpha / 2
    model = QuantileLinearModel(tau_lo, tau_hi, lr=config.lr, l2=config.l2)

    X_tr, y_tr = _pool(clients, "train")
    std = Standardizer.from_client_moments([ClientMoments.from_data("central", X_tr)])
    # Centralized training for a comparable number of gradient epochs.
    n_epochs = max(1, config.n_rounds) * max(1, config.n_local_epochs)
    weights = model.local_update(QuantileWeights.zeros(X_tr.shape[1]), std.transform(X_tr), y_tr, n_epochs=n_epochs)

    X_ca, y_ca = _pool(clients, "calib")
    lo_ca, hi_ca = model.predict(weights, std.transform(X_ca))
    qhat = global_conformal_qhat([full_report(conformity_scores(lo_ca, hi_ca, y_ca))], config.alpha)

    y_test, blocks = _predict_order(clients)
    los, his = [], []
    for X in blocks:
        lo, hi = conformal_predict(weights, std, model, X, qhat)
        los.append(lo)
        his.append(hi)
    return _finish(np.concatenate(los), np.concatenate(his), y_test)


def collect_centralized_gbm(clients: list[Client], config: ExperimentConfig) -> MethodPrediction:
    from sklearn.ensemble import GradientBoostingRegressor

    tau_lo, tau_hi = config.alpha / 2, 1 - config.alpha / 2
    X_tr, y_tr = _pool(clients, "train")
    std = Standardizer.from_client_moments([ClientMoments.from_data("central", X_tr)])
    Xtr = std.transform(X_tr)

    gbr_lo = GradientBoostingRegressor(loss="quantile", alpha=tau_lo, n_estimators=200,
                                       max_depth=3, learning_rate=0.05, random_state=config.seed)
    gbr_hi = GradientBoostingRegressor(loss="quantile", alpha=tau_hi, n_estimators=200,
                                       max_depth=3, learning_rate=0.05, random_state=config.seed)
    gbr_lo.fit(Xtr, y_tr)
    gbr_hi.fit(Xtr, y_tr)

    X_ca, y_ca = _pool(clients, "calib")
    Xca = std.transform(X_ca)
    lo_ca = np.minimum(gbr_lo.predict(Xca), gbr_hi.predict(Xca))
    hi_ca = np.maximum(gbr_lo.predict(Xca), gbr_hi.predict(Xca))
    qhat = global_conformal_qhat([full_report(conformity_scores(lo_ca, hi_ca, y_ca))], config.alpha)

    y_test, blocks = _predict_order(clients)
    los, his = [], []
    for X in blocks:
        Xs = std.transform(X)
        lo = np.minimum(gbr_lo.predict(Xs), gbr_hi.predict(Xs)) - qhat
        hi = np.maximum(gbr_lo.predict(Xs), gbr_hi.predict(Xs)) + qhat
        los.append(lo)
        his.append(hi)
    return _finish(np.concatenate(los), np.concatenate(his), y_test)


def collect_federated(clients: list[Client], config: ExperimentConfig) -> MethodPrediction:
    """The deployed federated conformal system under marginal (single global
    q-hat) calibration, for apples-to-apples comparison with the centralized
    baselines (which are also marginal). Group-conditional coverage is a
    separate axis evaluated in the grouped pipeline, not here."""
    from qsrnd.conformal.cqr import client_calibration_report
    from qsrnd.fl.dropout import round_participation_mask
    from qsrnd.fl.server import run_federated_training
    from qsrnd.utils.seeding import child_seed

    tau_lo, tau_hi = config.alpha / 2, 1 - config.alpha / 2
    model = QuantileLinearModel(tau_lo, tau_hi, lr=config.lr, l2=config.l2)
    train = run_federated_training(
        clients, model, n_rounds=config.n_rounds, n_local_epochs=config.n_local_epochs,
        dropout_rate=config.dropout_rate, seed=config.seed,
    )
    weights, std = train.weights, train.standardizer

    calib_dropout = config.calib_dropout_rate if config.calib_dropout_rate is not None else config.dropout_rate
    mask = round_participation_mask(
        [c.client_id for c in clients], round_idx=-1, dropout_rate=calib_dropout,
        seed=child_seed(config.seed, "calib_round"), min_participants=1,
    )
    reports = []
    for c, part in zip(clients, mask):
        if not part:
            continue
        Xc, yc = c.split("calib")
        reports.append(client_calibration_report(weights, std, model, Xc, yc, comm_cap=config.comm_cap))
    qhat = global_conformal_qhat(reports, config.alpha)

    y_test, blocks = _predict_order(clients)
    los, his = [], []
    for X in blocks:
        lo, hi = conformal_predict(weights, std, model, X, qhat)
        los.append(lo)
        his.append(hi)
    return _finish(np.concatenate(los), np.concatenate(his), y_test)


COLLECTORS = {
    "federated": collect_federated,
    "centralized_linear": collect_centralized_linear,
    "centralized_gbm": collect_centralized_gbm,
}
