"""
Clinical decision-analytic layer: net benefit and the treatment threshold.

The system's learned output is a conformal interval on estimated AF burden.
Turning that into an anticoagulation recommendation requires a decision
threshold, and the honest, literature-grounded way to set it is by *net
benefit* (Vickers & Elkin, Med Decis Making 2006;26(6):565-574), NOT an
arbitrary probability or uncertainty cutoff.

Net benefit at a threshold probability ``pt``:

    NB = TP/n - (FP/n) * (pt / (1 - pt))

``pt`` is the clinician/patient indifference probability: the risk level at
which the expected harm of treating equals the expected harm of not treating.
The odds ``pt/(1-pt)`` is the *exchange rate* - how many false positives (here,
patients anticoagulated who did not need it, incurring bleeding risk) are worth
one true positive (a patient correctly anticoagulated).

For atrial fibrillation this exchange rate is exactly the contested
stroke-NNT-vs-bleed-NNH tradeoff. At low CHA2DS2-VASc the harm of unnecessary
anticoagulation (intracranial-haemorrhage NNH ~143, major-bleed NNH ~42 at
HAS-BLED 3) can exceed its stroke-prevention benefit (NNT ~278-833 at
CHA2DS2-VASc 0-1); the sign flips by CHA2DS2-VASc >= 2 (NNT ~67). We never
hardcode a single ``pt`` - the API exposes the derivation and a decision curve
sweeps a plausible range, as decision-curve analysis requires.

Two references bound every decision curve:
  * treat-none: NB = 0 by construction (treat no one).
  * treat-all:  NB = pi - (1 - pi) * pt/(1-pt), pi = event prevalence.
A model is clinically useful only where its curve exceeds BOTH references.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def threshold_odds(pt: float) -> float:
    """The exchange rate pt/(1-pt). Raises on pt outside the open interval
    (0, 1): pt=0 would mean 'treat regardless' (odds 0, no FP penalty) and
    pt=1 'never treat' (infinite penalty); neither is a usable threshold and
    both signal a caller error rather than a point to evaluate."""
    if not (0.0 < pt < 1.0):
        raise ValueError("pt must lie in the open interval (0, 1)")
    return pt / (1.0 - pt)


def threshold_from_nnt_nnh(nnt: float, nnh: float, harm_weight: float = 1.0) -> float:
    """Derive the decision threshold probability ``pt`` from the
    stroke-prevention NNT and the bleeding NNH, transparently.

    Benefit per correctly treated patient ~ 1/NNT (a stroke risk addressed);
    harm per incorrectly treated patient ~ harm_weight/NNH (a bleed induced).
    The DCA exchange rate is harm-of-FP over benefit-of-TP:

        r = (1/NNH * harm_weight) / (1/NNT) = (NNT / NNH) * harm_weight
        pt = r / (1 + r)

    ``harm_weight`` lets a reviewer encode net-clinical-benefit weighting (an
    intracranial haemorrhage is widely judged worse than an ischaemic stroke,
    so harm_weight > 1 raises the bar for recommending treatment). This is a
    transparent derivation for setting a plausible threshold, NOT a validated
    clinical formula; the paper reports results across a swept range, never a
    single derived point in isolation.
    """
    if nnt <= 0 or nnh <= 0:
        raise ValueError("nnt and nnh must be positive")
    if harm_weight <= 0:
        raise ValueError("harm_weight must be positive")
    r = (nnt / nnh) * harm_weight
    return float(r / (1.0 + r))


def net_benefit(y_true: np.ndarray, treated: np.ndarray, pt: float) -> float:
    """Net benefit of a binary treat/no-treat decision vector.

    ``y_true``  : bool-like, patient truly warrants treatment (the outcome).
    ``treated`` : bool-like, the decision to treat.
    Normalised by the FULL n, so that declining to treat a true positive is
    penalised (it loses that TP) - this is what stops a trivial 'treat no one'
    or over-deferring policy from looking good.
    """
    y_true = np.asarray(y_true, dtype=bool)
    treated = np.asarray(treated, dtype=bool)
    if y_true.shape != treated.shape:
        raise ValueError("y_true and treated must have the same shape")
    n = len(y_true)
    if n == 0:
        return float("nan")
    tp = int(np.sum(treated & y_true))
    fp = int(np.sum(treated & ~y_true))
    return float(tp / n - (fp / n) * threshold_odds(pt))


def treat_all_net_benefit(y_true: np.ndarray, pt: float) -> float:
    """NB of the treat-everyone reference policy."""
    y_true = np.asarray(y_true, dtype=bool)
    return net_benefit(y_true, np.ones_like(y_true, dtype=bool), pt)


def treat_none_net_benefit() -> float:
    """NB of the treat-no-one reference policy: 0 by construction."""
    return 0.0


@dataclass
class DecisionCurvePoint:
    pt: float
    nb_model: float
    nb_treat_all: float
    nb_treat_none: float


def decision_curve(
    y_true: np.ndarray, score: np.ndarray, thresholds: np.ndarray,
) -> list[DecisionCurvePoint]:
    """Decision-curve analysis: for each threshold ``pt``, treat where the
    predicted risk ``score`` >= pt, and compare model NB against the treat-all
    and treat-none references. ``score`` is a continuous predicted risk in the
    same units as the thresholds (here [0, 1])."""
    y_true = np.asarray(y_true, dtype=bool)
    score = np.asarray(score, dtype=float)
    if y_true.shape != score.shape:
        raise ValueError("y_true and score must have the same shape")
    out = []
    for pt in thresholds:
        pt = float(pt)
        treated = score >= pt
        out.append(DecisionCurvePoint(
            pt=pt,
            nb_model=net_benefit(y_true, treated, pt),
            nb_treat_all=treat_all_net_benefit(y_true, pt),
            nb_treat_none=treat_none_net_benefit(),
        ))
    return out
