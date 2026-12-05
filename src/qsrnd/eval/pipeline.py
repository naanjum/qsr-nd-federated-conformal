"""
End-to-end experiment: federated training -> federated conformal
calibration -> held-out coverage evaluation, all under a single (dropout,
communication-cap) system-constraint setting.

Three separate participation masks are drawn per experiment - training
rounds, the calibration round, and (implicitly) evaluation - because these
are genuinely different events in a deployed system: a client can be online
for training rounds earlier in the week and offline during the one
calibration exchange, or vice versa. Coupling them would understate how
badly dropout can interact with the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsrnd.conformal.cqr import (
    client_calibration_report,
    conformal_predict,
    global_conformal_qhat,
)
from qsrnd.data.client import Client
from qsrnd.eval.coverage import (
    CoverageResult,
    evaluate_coverage,
    per_client_coverage,
    worst_client_coverage,
)
from qsrnd.fl.dropout import round_participation_mask
from qsrnd.fl.server import run_federated_training
from qsrnd.models.quantile_model import QuantileLinearModel
from qsrnd.utils.seeding import child_seed


@dataclass
class ExperimentConfig:
    alpha: float = 0.1                 # target miscoverage -> nominal 1-alpha coverage
    n_rounds: int = 30
    n_local_epochs: int = 20
    lr: float = 0.05
    l2: float = 1e-3
    dropout_rate: float = 0.0
    calib_dropout_rate: float | None = None  # defaults to dropout_rate if None
    comm_cap: int | None = None        # None = uncapped (send full calibration residuals)
    min_test_epochs: int = 5
    seed: int = 0


@dataclass
class ExperimentResult:
    config: ExperimentConfig
    qhat: float
    marginal: CoverageResult
    per_client: dict[str, CoverageResult]
    worst_client_id: str | None
    worst_client_coverage: float
    n_calib_clients_participated: int
    n_calib_clients_total: int


def run_experiment(clients: list[Client], config: ExperimentConfig) -> ExperimentResult:
    tau_lo, tau_hi = config.alpha / 2, 1 - config.alpha / 2
    model = QuantileLinearModel(tau_lo, tau_hi, lr=config.lr, l2=config.l2)

    train_result = run_federated_training(
        clients, model,
        n_rounds=config.n_rounds, n_local_epochs=config.n_local_epochs,
        dropout_rate=config.dropout_rate, seed=config.seed,
    )
    weights, standardizer = train_result.weights, train_result.standardizer

    calib_dropout = config.calib_dropout_rate if config.calib_dropout_rate is not None else config.dropout_rate
    client_ids = [c.client_id for c in clients]
    calib_mask = round_participation_mask(
        client_ids, round_idx=-1, dropout_rate=calib_dropout,
        seed=child_seed(config.seed, "calib_round"), min_participants=1,
    )

    reports = []
    for c, participates in zip(clients, calib_mask):
        if not participates:
            continue
        X_calib, y_calib = c.split("calib")
        reports.append(client_calibration_report(
            weights, standardizer, model, X_calib, y_calib, comm_cap=config.comm_cap,
        ))
    qhat = global_conformal_qhat(reports, config.alpha)

    all_lo, all_hi, all_y, all_ids = [], [], [], []
    for c in clients:
        X_test, y_test = c.split("test")
        if len(X_test) == 0:
            continue
        lo, hi = conformal_predict(weights, standardizer, model, X_test, qhat)
        all_lo.append(lo)
        all_hi.append(hi)
        all_y.append(y_test)
        all_ids.append(np.full(len(y_test), c.client_id))

    y = np.concatenate(all_y)
    lo = np.concatenate(all_lo)
    hi = np.concatenate(all_hi)
    ids = np.concatenate(all_ids)

    marginal = evaluate_coverage(y, lo, hi)
    per_client = per_client_coverage(y, lo, hi, ids, min_test_epochs=config.min_test_epochs)
    worst_id, worst_cov = worst_client_coverage(per_client)

    return ExperimentResult(
        config=config, qhat=qhat, marginal=marginal, per_client=per_client,
        worst_client_id=worst_id, worst_client_coverage=worst_cov,
        n_calib_clients_participated=int(calib_mask.sum()), n_calib_clients_total=len(clients),
    )
