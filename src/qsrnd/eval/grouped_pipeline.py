"""
Grouped end-to-end experiment: federated training -> federated group-conditional
(Mondrian) conformal calibration -> net-benefit deferral -> evaluation.

This is the deployed-system path the paper evaluates. It extends the marginal
pipeline (qsrnd.eval.pipeline) in two ways, each matching one of the project's
two contributions:

  1. Group-conditional coverage: a separate q-hat per group (client.group), so
     the per-group guarantee holds, not just the marginal one. The result also
     carries the per-group coverage under a SINGLE global q-hat, so the paper
     can show directly what Mondrian buys (and what the marginal-only baseline
     misses on a weak subgroup).

  2. Net-benefit deferral: the conformal interval is turned into a
     treat / no-treat / defer decision against a clinical threshold tau, and
     summarised against the forced-decision baseline. The decided-set error
     rate is reported because that is the quantity the deferral controls.

Kept separate from run_experiment so the existing marginal path and its tests
are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsrnd.conformal.cqr import client_calibration_report, conformal_predict
from qsrnd.conformal.mondrian import MondrianCalibration, fit_mondrian_qhats
from qsrnd.data.client import Client
from qsrnd.decision.deferral import (
    decision_error_rate,
    defer_decisions,
    selective_summary,
)
from qsrnd.decision.net_benefit import threshold_from_nnt_nnh
from qsrnd.eval.coverage import CoverageResult, evaluate_coverage, per_client_coverage
from qsrnd.eval.pipeline import ExperimentConfig
from qsrnd.fl.dropout import round_participation_mask
from qsrnd.fl.server import run_federated_training
from qsrnd.models.quantile_model import QuantileLinearModel
from qsrnd.utils.seeding import child_seed

_UNGROUPED = "__ungrouped__"


def _group_key(c: Client) -> str:
    return c.group if c.group is not None else _UNGROUPED


@dataclass
class GroupedExperimentResult:
    config: ExperimentConfig
    tau: float
    pt: float
    mondrian: MondrianCalibration
    marginal: CoverageResult                       # system (per-group q-hats applied)
    per_group_mondrian: dict[str, CoverageResult]  # per-group coverage, Mondrian q-hats
    per_group_global: dict[str, CoverageResult]    # per-group coverage, single global q-hat
    deferral: object                               # SelectiveSummary
    n_decided: int
    n_decision_errors: int
    decided_error_rate: float


def run_grouped_experiment(
    clients: list[Client],
    config: ExperimentConfig,
    *,
    tau: float = 0.5,
    pt: float | None = None,
    nnt: float | None = None,
    nnh: float | None = None,
    harm_weight: float = 1.0,
) -> GroupedExperimentResult:
    """``tau`` is the decision threshold on estimated burden ("clinically
    significant AF burden"). ``pt`` is the net-benefit weight; if not given it
    is derived from ``nnt``/``nnh`` (via threshold_from_nnt_nnh), else defaults
    to ``tau``. A patient "warrants treatment" iff true burden >= tau."""
    if pt is None:
        pt = threshold_from_nnt_nnh(nnt, nnh, harm_weight) if (nnt and nnh) else tau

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

    # Federated calibration reports, bucketed by group.
    reports_by_group: dict[str, list] = {}
    for c, participates in zip(clients, calib_mask):
        if not participates:
            continue
        X_calib, y_calib = c.split("calib")
        rep = client_calibration_report(
            weights, standardizer, model, X_calib, y_calib, comm_cap=config.comm_cap,
        )
        reports_by_group.setdefault(_group_key(c), []).append(rep)

    known_groups = sorted({_group_key(c) for c in clients})
    mondrian = fit_mondrian_qhats(reports_by_group, config.alpha, known_groups=known_groups)

    # Predict on held-out test epochs, applying each point's group q-hat
    # (Mondrian) and, in parallel, the single global q-hat (baseline).
    m_lo, m_hi, g_lo, g_hi, ys, grp_ids = [], [], [], [], [], []
    for c in clients:
        X_test, y_test = c.split("test")
        if len(X_test) == 0:
            continue
        gkey = _group_key(c)
        lo_m, hi_m = conformal_predict(weights, standardizer, model, X_test, mondrian.qhat_for(gkey))
        lo_g, hi_g = conformal_predict(weights, standardizer, model, X_test, mondrian.global_qhat)
        m_lo.append(lo_m); m_hi.append(hi_m)
        g_lo.append(lo_g); g_hi.append(hi_g)
        ys.append(y_test)
        grp_ids.append(np.full(len(y_test), gkey))

    y = np.concatenate(ys)
    m_lo = np.concatenate(m_lo); m_hi = np.concatenate(m_hi)
    g_lo = np.concatenate(g_lo); g_hi = np.concatenate(g_hi)
    groups = np.concatenate(grp_ids)

    marginal = evaluate_coverage(y, m_lo, m_hi)
    per_group_mondrian = per_client_coverage(y, m_lo, m_hi, groups, min_test_epochs=config.min_test_epochs)
    per_group_global = per_client_coverage(y, g_lo, g_hi, groups, min_test_epochs=config.min_test_epochs)

    # Net-benefit deferral on the deployed (Mondrian) intervals.
    decisions = defer_decisions(m_lo, m_hi, tau)
    warrants = y >= tau
    point = (m_lo + m_hi) / 2.0
    deferral = selective_summary(decisions, point, warrants, pt=pt, tau=tau)
    n_dec, n_err, err_rate = decision_error_rate(decisions, warrants)

    return GroupedExperimentResult(
        config=config, tau=tau, pt=pt, mondrian=mondrian,
        marginal=marginal, per_group_mondrian=per_group_mondrian,
        per_group_global=per_group_global, deferral=deferral,
        n_decided=n_dec, n_decision_errors=n_err, decided_error_rate=err_rate,
    )
