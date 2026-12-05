"""
The main comparison the paper reports, in two parts, all computed from runs:

A. MODEL comparison - federated conformal vs centralized-linear vs
   centralized-GBM, each scored on the identical pooled test set by coverage,
   mean interval width, AUROC, ECE and Brier. Isolates the cost of federation
   (federated vs centralized-linear) and of the FedAvg-forced linearity
   (centralized-linear vs centralized-GBM).

B. DEFERRAL-RULE comparison on one fixed set of intervals (the deployed
   federated system), at a MATCHED abstention budget: net-benefit deferral vs
   the naive fixed-width rule vs forced (no deferral). Matching the deferral
   rate is what makes this fair - the question is not "does abstaining help"
   (trivially yes) but "given the same fraction of cases escalated, does the
   net-benefit rule escalate the RIGHT ones", measured by decided-set error
   rate and net benefit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from qsrnd.data.client import Client
from qsrnd.decision.deferral import (
    DEFER,
    TREAT,
    decision_error_rate,
    defer_decisions,
    point_decisions,
    width_defer_decisions,
)
from qsrnd.decision.net_benefit import net_benefit, threshold_from_nnt_nnh
from qsrnd.eval.baselines import COLLECTORS, MethodPrediction
from qsrnd.eval.coverage import evaluate_coverage
from qsrnd.eval.metrics import classification_metrics
from qsrnd.eval.pipeline import ExperimentConfig


@dataclass
class ModelRow:
    method: str
    coverage: float
    mean_width: float
    auroc: float
    ece: float
    brier: float
    f1: float


@dataclass
class DeferralRow:
    rule: str
    deferral_rate: float
    decided_error_rate: float
    net_benefit: float


def _model_row(method: str, pred: MethodPrediction, tau: float) -> ModelRow:
    cov = evaluate_coverage(pred.y, pred.lo, pred.hi)
    warrants = pred.y >= tau
    cm = classification_metrics(warrants, pred.point, threshold=tau)
    return ModelRow(
        method=method, coverage=cov.coverage, mean_width=cov.mean_width,
        auroc=cm.auroc, ece=cm.ece, brier=cm.brier, f1=cm.f1,
    )


def compare_models(clients: list[Client], config: ExperimentConfig, *, tau: float = 0.5) -> list[ModelRow]:
    rows = []
    for name, collector in COLLECTORS.items():
        rows.append(_model_row(name, collector(clients, config), tau))
    return rows


def _nb_of(decisions: np.ndarray, warrants: np.ndarray, pt: float) -> float:
    return net_benefit(warrants, decisions == TREAT, pt)


def compare_deferral_rules(
    pred: MethodPrediction, *, tau: float = 0.5, pt: float | None = None,
    nnt: float | None = None, nnh: float | None = None,
) -> list[DeferralRow]:
    """Compare deferral rules on one set of intervals at a matched abstention
    budget. The fixed-width rule's threshold is chosen so it defers the SAME
    fraction as the net-benefit rule, so the comparison is about WHICH cases
    each escalates, not how many."""
    if pt is None:
        pt = threshold_from_nnt_nnh(nnt, nnh) if (nnt and nnh) else tau
    warrants = pred.y >= tau

    nb_decisions = defer_decisions(pred.lo, pred.hi, tau)
    defer_frac = float(np.mean(nb_decisions == DEFER))

    # Match the fixed-width rule to the same deferral fraction: defer the widest
    # `defer_frac` of intervals. If defer_frac is 0 or 1, fall back to no/full.
    widths = pred.hi - pred.lo
    if 0.0 < defer_frac < 1.0:
        max_width = float(np.quantile(widths, 1.0 - defer_frac))
    else:
        max_width = float("inf") if defer_frac == 0.0 else -1.0
    width_decisions = width_defer_decisions(pred.lo, pred.hi, tau, max_width)

    forced = np.where(point_decisions(pred.point, tau) == TREAT, TREAT, 0)

    rows = []
    for rule, dec in (("net_benefit", nb_decisions), ("fixed_width", width_decisions), ("forced", forced)):
        _n_dec, _n_err, err = decision_error_rate(dec, warrants)
        rows.append(DeferralRow(
            rule=rule,
            deferral_rate=float(np.mean(dec == DEFER)),
            decided_error_rate=err,
            net_benefit=_nb_of(dec, warrants, pt),
        ))
    return rows


def comparison_to_dict(models: list[ModelRow], deferral: list[DeferralRow]) -> dict:
    return {
        "models": [asdict(r) for r in models],
        "deferral_rules": [asdict(r) for r in deferral],
    }
