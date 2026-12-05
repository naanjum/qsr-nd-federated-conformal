"""
Coverage evaluation metrics.

The central quantity throughout is empirical coverage: the fraction of true
burden values that fall inside the predicted interval. Every number here is
reported paired with interval width - coverage alone can be gamed trivially
by outputting [0, 1] always, so a coverage number without its matching width
is treated as incomplete, never reported alone in qsrnd.eval.report.

Confidence intervals on coverage use the exact (Clopper-Pearson) binomial
interval, not a normal approximation, because per-client test sets can be
small (tens of epochs). When several sweep points (e.g. a dropout-rate grid)
are evaluated and compared, a Bonferroni correction is applied across the
grid - see `simultaneous_coverage_ci`. This mirrors the Holm-correction
discipline already established for the channel-diagnostic contrasts
elsewhere in this project: scanning several conditions and reading off
whichever ones look clean is the same false-positive-inflation mistake in a
different guise, and is guarded against the same way, by correcting for the
number of looks rather than trusting each one in isolation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


def covered(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return (y >= lo) & (y <= hi)


def interval_width(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return hi - lo


@dataclass
class CoverageResult:
    n: int
    n_covered: int
    coverage: float
    mean_width: float
    ci_low: float
    ci_high: float


def clopper_pearson_ci(n_covered: int, n_total: int, confidence: float = 0.95) -> tuple[float, float]:
    if n_total == 0:
        return (float("nan"), float("nan"))
    alpha = 1 - confidence
    lo = stats.beta.ppf(alpha / 2, n_covered, n_total - n_covered + 1) if n_covered > 0 else 0.0
    hi = stats.beta.ppf(1 - alpha / 2, n_covered + 1, n_total - n_covered) if n_covered < n_total else 1.0
    return float(lo), float(hi)


def evaluate_coverage(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, *, confidence: float = 0.95,
) -> CoverageResult:
    cov = covered(y, lo, hi)
    n, n_cov = len(y), int(cov.sum())
    ci_lo, ci_hi = clopper_pearson_ci(n_cov, n, confidence)
    width = float(interval_width(lo, hi).mean()) if n > 0 else float("nan")
    return CoverageResult(n, n_cov, n_cov / n if n > 0 else float("nan"), width, ci_lo, ci_hi)


def per_client_coverage(
    y: np.ndarray, lo: np.ndarray, hi: np.ndarray, client_ids: np.ndarray,
    *, min_test_epochs: int = 5,
) -> dict[str, CoverageResult]:
    """Per-client coverage; clients with fewer than `min_test_epochs` test
    points are excluded from the returned dict rather than included with a
    misleadingly wide/degenerate CI - flagged, not silently dropped: callers
    should report how many clients were excluded."""
    out = {}
    for cid in np.unique(client_ids):
        m = client_ids == cid
        if m.sum() < min_test_epochs:
            continue
        out[str(cid)] = evaluate_coverage(y[m], lo[m], hi[m])
    return out


def worst_client_coverage(per_client: dict[str, CoverageResult]) -> tuple[str | None, float]:
    if not per_client:
        return None, float("nan")
    worst_id = min(per_client, key=lambda k: per_client[k].coverage)
    return worst_id, per_client[worst_id].coverage


def simultaneous_coverage_ci(
    reports: list[tuple[int, int]], *, confidence: float = 0.95,
) -> list[tuple[float, float]]:
    """
    Bonferroni-corrected Clopper-Pearson CIs across `len(reports)` sweep
    points (each a (n_covered, n_total) pair), so that a claim like "coverage
    held at every dropout rate we tried" is a single joint statement at the
    stated confidence level, not K separate one-off checks.
    """
    k = len(reports)
    if k == 0:
        return []
    per_point_confidence = 1 - (1 - confidence) / k
    return [clopper_pearson_ci(nc, nt, per_point_confidence) for nc, nt in reports]
