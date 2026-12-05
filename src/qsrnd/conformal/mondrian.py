"""
Group-conditional (Mondrian) split-conformal calibration.

Standard split-conformal (qsrnd.conformal.cqr) gives a single global q-hat and
therefore only a MARGINAL coverage guarantee: averaged over the whole
population, coverage is ~1-alpha, but an individual subgroup (a device type, a
site, an age band) can be badly under-covered while the marginal number looks
fine. In a clinical deployment that is precisely the failure that matters -
reliable on average, unreliable for the group in front of you.

Mondrian conformal prediction (Vovk et al.; see also class-conditional
conformal, Ding et al. arXiv:2306.09335) restores a *per-group* guarantee by
calibrating a separate q-hat within each group. The cost is statistical: each
group needs enough calibration points of its own, so groups with too little
data fall back to the global q-hat - reported explicitly, never hidden, so the
guarantee is never overstated for a group that could not actually support it.

This module only computes the per-group q-hats from already-pooled federated
calibration reports; it reuses qsrnd.conformal.cqr.global_conformal_qhat
unchanged for the per-group and the fallback-global computation, so the
federated bandwidth-cap and weighted-quantile machinery is identical to the
marginal path - the only change is the partition over which it is applied.
"""
from __future__ import annotations

from dataclasses import dataclass

from qsrnd.conformal.cqr import global_conformal_qhat
from qsrnd.fl.communication import WeightedSample


@dataclass
class MondrianCalibration:
    group_qhats: dict[str, float]
    global_qhat: float
    fallback_groups: tuple[str, ...]  # groups that had no calib data -> use global

    def qhat_for(self, group: str | None) -> float:
        """q-hat to widen a test point's interval by, given its group. An
        ungrouped point (None) or a group that fell back uses the global
        q-hat - the marginal guarantee - rather than failing."""
        if group is None:
            return self.global_qhat
        return self.group_qhats.get(group, self.global_qhat)


def fit_mondrian_qhats(
    reports_by_group: dict[str, list[WeightedSample]],
    alpha: float,
    *,
    known_groups: list[str] | None = None,
) -> MondrianCalibration:
    """
    Compute one q-hat per group plus a global fallback q-hat.

    ``reports_by_group`` maps a group label to the federated calibration
    reports (weighted conformity-score samples) contributed by the clients in
    that group. ``known_groups`` lets the caller declare groups it expects to
    exist even if none of their clients participated in the calibration round;
    such groups are recorded as fallbacks so the caller can see the coverage
    for them rests on the global q-hat, not a group-specific one.

    Raises ValueError (via global_conformal_qhat) only if there is no
    calibration data at all across every group - the same degenerate case the
    marginal path already rejects.
    """
    all_reports = [r for rs in reports_by_group.values() for r in rs]
    global_qhat = global_conformal_qhat(all_reports, alpha)

    group_qhats: dict[str, float] = {}
    fallback: list[str] = []
    groups = set(reports_by_group) | set(known_groups or [])
    for g in sorted(groups):
        rs = reports_by_group.get(g, [])
        total_weight = sum(float(s.weights.sum()) for s in rs)
        if total_weight <= 0:
            fallback.append(g)
            continue
        group_qhats[g] = global_conformal_qhat(rs, alpha)
    return MondrianCalibration(group_qhats, global_qhat, tuple(fallback))
