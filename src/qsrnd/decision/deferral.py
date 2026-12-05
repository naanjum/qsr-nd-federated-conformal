"""
Net-benefit-aware selective prediction (deferral) - the project's method core.

Novelty: the abstention boundary is the *clinical decision threshold*, not a
raw uncertainty width. Given a conformal interval [lo, hi] on estimated risk
and a treatment threshold ``tau`` (set by net benefit; see
qsrnd.decision.net_benefit):

    hi < tau          -> NO_TREAT  (confidently below the treat threshold)
    lo > tau          -> TREAT     (confidently above it)
    lo <= tau <= hi   -> DEFER     (the interval straddles the decision
                                    boundary: the calibrated uncertainty is
                                    wide enough that the treat/no-treat call
                                    cannot be made at the guaranteed
                                    confidence level)

Deferred cases are escalated to a clinician rather than auto-decided. Because
the conformal interval carries a coverage guarantee, abstaining exactly when
the interval crosses ``tau`` means the model declines precisely where its own
calibrated evidence cannot resolve the decision - which is where overtreatment
bleeds and missed strokes both concentrate. Contrast with a raw-width rule
(defer when hi-lo > w): that abstains on wide intervals even when the whole
interval sits far on one side of ``tau`` (decision obvious) and commits on
narrow intervals straddling ``tau`` (decision genuinely ambiguous) - exactly
backwards for the clinical goal.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Decision codes.
TREAT = 1
NO_TREAT = 0
DEFER = -1


def defer_decisions(lo: np.ndarray, hi: np.ndarray, tau: float) -> np.ndarray:
    """Map conformal intervals to {TREAT, NO_TREAT, DEFER} against threshold
    ``tau``. A point exactly on an edge (lo == tau or hi == tau) is treated as
    straddling (DEFER): the guarantee cannot distinguish it from the boundary,
    so the conservative, auditable choice is to escalate rather than commit."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if lo.shape != hi.shape:
        raise ValueError("lo and hi must have the same shape")
    if np.any(hi < lo):
        raise ValueError("hi must be >= lo elementwise")
    decisions = np.full(lo.shape, DEFER, dtype=int)
    decisions[hi < tau] = NO_TREAT
    decisions[lo > tau] = TREAT
    return decisions


def width_defer_decisions(lo: np.ndarray, hi: np.ndarray, tau: float, max_width: float) -> np.ndarray:
    """Baseline deferral rule: abstain when the interval is WIDER than
    ``max_width``, otherwise decide by the midpoint against ``tau``. This is the
    naive uncertainty-width rule the net-benefit rule is compared against. It is
    miscalibrated to the decision: it abstains on a wide interval even when the
    whole interval sits far on one side of ``tau`` (decision obvious) and
    commits on a narrow interval straddling ``tau`` (decision genuinely
    ambiguous) - the opposite of what the clinical goal wants."""
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    if lo.shape != hi.shape:
        raise ValueError("lo and hi must have the same shape")
    if np.any(hi < lo):
        raise ValueError("hi must be >= lo elementwise")
    mid = (lo + hi) / 2.0
    decisions = np.where(mid >= tau, TREAT, NO_TREAT).astype(int)
    decisions[(hi - lo) > max_width] = DEFER
    return decisions


def point_decisions(point: np.ndarray, tau: float) -> np.ndarray:
    """Forced-decision baseline: treat where the point estimate >= tau, never
    abstain. This is the fixed-threshold policy the deferral system must beat
    on net benefit to justify abstaining at all."""
    point = np.asarray(point, dtype=float)
    return np.where(point >= tau, TREAT, NO_TREAT).astype(int)


def decision_error_rate(decisions: np.ndarray, warrants: np.ndarray) -> tuple[int, int, float]:
    """Error rate among DECIDED (non-deferred) cases.

    ``warrants``: bool-like, whether the case truly warrants treatment
    (true risk >= tau). A decided case is wrong when its TREAT/NO_TREAT call
    disagrees with ``warrants``.

    This is the quantity the deferral design controls: a decided TREAT means
    the whole interval sits above tau, so it is wrong only if the true value
    was not covered (fell below lo); likewise for NO_TREAT. Hence the
    decided-set error rate is bounded by the conformal miscoverage (<= alpha),
    which is exactly what the known-answer validation checks empirically.
    """
    decisions = np.asarray(decisions, dtype=int)
    warrants = np.asarray(warrants, dtype=bool)
    if decisions.shape != warrants.shape:
        raise ValueError("decisions and warrants must have the same shape")
    decided = decisions != DEFER
    n_dec = int(decided.sum())
    if n_dec == 0:
        return 0, 0, float("nan")
    decided_treat = decisions[decided] == TREAT
    n_err = int(np.sum(decided_treat != warrants[decided]))
    return n_dec, n_err, n_err / n_dec


@dataclass
class SelectiveSummary:
    n: int
    n_treat: int
    n_no_treat: int
    n_defer: int
    deferral_rate: float
    # All net-benefit figures below are normalised by the FULL n, so they are
    # directly comparable across policies regardless of how many are deferred.
    net_benefit_selective: float   # deferred count as 'not treated'
    net_benefit_forced: float      # the point-estimate baseline, no deferral
    net_benefit_oracle_defer: float  # upper ref: clinician resolves deferred correctly


def selective_summary(
    decisions: np.ndarray,
    point: np.ndarray,
    y_true: np.ndarray,
    pt: float,
    tau: float,
) -> SelectiveSummary:
    """Summarise a deferral policy against the forced-decision baseline.

    ``decisions`` : output of defer_decisions (TREAT/NO_TREAT/DEFER).
    ``point``     : point risk estimate, for the forced baseline.
    ``y_true``    : bool-like, patient truly warrants treatment (the outcome).
    ``pt``        : threshold probability for net-benefit weighting.
    ``tau``       : the decision threshold used to form ``decisions`` (for the
                    forced baseline, which treats where point >= tau).

    net_benefit_oracle_defer models the intended division of labour: the
    clinician handles the deferred cases and (in the best case) decides them
    correctly. It is an upper reference, NOT a claim the system achieves it;
    the paper reports it alongside the selective NB so a reviewer sees the
    ceiling the deferral buys.
    """
    from qsrnd.decision.net_benefit import net_benefit

    decisions = np.asarray(decisions, dtype=int)
    y_true = np.asarray(y_true, dtype=bool)
    if decisions.shape != y_true.shape:
        raise ValueError("decisions and y_true must have the same shape")
    n = len(decisions)

    treated_selective = decisions == TREAT
    deferred = decisions == DEFER

    # Oracle: clinician treats a deferred patient iff they truly warrant it.
    treated_oracle = treated_selective | (deferred & y_true)

    forced = point_decisions(point, tau) == TREAT

    return SelectiveSummary(
        n=n,
        n_treat=int(np.sum(decisions == TREAT)),
        n_no_treat=int(np.sum(decisions == NO_TREAT)),
        n_defer=int(np.sum(deferred)),
        deferral_rate=float(np.mean(deferred)) if n > 0 else float("nan"),
        net_benefit_selective=net_benefit(y_true, treated_selective, pt),
        net_benefit_forced=net_benefit(y_true, forced, pt),
        net_benefit_oracle_defer=net_benefit(y_true, treated_oracle, pt),
    )
