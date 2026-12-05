"""
Discrimination and calibration metrics for the AF-flag evaluation.

The regression target is AF burden in [0, 1]; a decision/classification view is
obtained by thresholding (a case "warrants treatment" iff true burden >= tau,
and the model's scalar risk score is its point estimate of burden). These
metrics are reported ALONGSIDE conformal coverage and net benefit, never
instead of them - a high AUROC with poor calibration or no clinical utility is
exactly the failure mode TRIPOD+AI calls out, so discrimination, calibration,
and decision-analytic utility are always reported together.

Calibration here means the Expected Calibration Error (Naeini et al. 2015; Guo
et al., ICML 2017) and the Brier score - standard, with no external dependency
beyond scikit-learn for AUROC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


def _binary(y: np.ndarray) -> np.ndarray:
    return np.asarray(y, dtype=bool)


def auroc(y_true: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve. Returns nan when only one class is present
    (AUROC is undefined then) rather than raising, so a sweep cell with a
    degenerate outcome does not crash the whole comparison."""
    y = _binary(y_true)
    if y.all() or (~y).all():
        return float("nan")
    return float(roc_auc_score(y, np.asarray(score, dtype=float)))


def _counts_at(y_true: np.ndarray, pred_pos: np.ndarray) -> tuple[int, int, int, int]:
    y = _binary(y_true)
    p = _binary(pred_pos)
    tp = int(np.sum(p & y))
    fp = int(np.sum(p & ~y))
    tn = int(np.sum(~p & ~y))
    fn = int(np.sum(~p & y))
    return tp, fp, tn, fn


def precision_recall_f1(y_true: np.ndarray, pred_pos: np.ndarray) -> tuple[float, float, float]:
    tp, fp, _tn, fn = _counts_at(y_true, pred_pos)
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    if np.isnan(precision) or np.isnan(recall) or (precision + recall) == 0:
        f1 = float("nan")
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


def accuracy(y_true: np.ndarray, pred_pos: np.ndarray) -> float:
    tp, fp, tn, fn = _counts_at(y_true, pred_pos)
    n = tp + fp + tn + fn
    return (tp + tn) / n if n > 0 else float("nan")


def brier_score(y_true: np.ndarray, score: np.ndarray) -> float:
    y = _binary(y_true).astype(float)
    s = np.clip(np.asarray(score, dtype=float), 0.0, 1.0)
    if len(y) == 0:
        return float("nan")
    return float(np.mean((s - y) ** 2))


def expected_calibration_error(
    y_true: np.ndarray, score: np.ndarray, *, n_bins: int = 10,
) -> float:
    """ECE with equal-width bins on [0, 1]. For each bin, |mean score - mean
    outcome| weighted by the bin's share of points. Lower is better; 0 means
    the score is perfectly calibrated at this bin resolution."""
    y = _binary(y_true).astype(float)
    s = np.clip(np.asarray(score, dtype=float), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # bin index in [0, n_bins-1]; the right edge (1.0) goes in the last bin.
    idx = np.clip(np.digitize(s, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        conf = s[m].mean()
        acc = y[m].mean()
        ece += (m.sum() / n) * abs(conf - acc)
    return float(ece)


@dataclass
class ClassificationMetrics:
    auroc: float
    f1: float
    precision: float
    recall: float
    accuracy: float
    ece: float
    brier: float


def classification_metrics(
    y_true: np.ndarray, score: np.ndarray, *, threshold: float, n_bins: int = 10,
) -> ClassificationMetrics:
    """Full discrimination + calibration summary. ``threshold`` turns the
    scalar risk ``score`` into a positive/negative call for the
    precision/recall/F1/accuracy figures; AUROC/ECE/Brier use the raw score."""
    pred_pos = np.asarray(score, dtype=float) >= threshold
    precision, recall, f1 = precision_recall_f1(y_true, pred_pos)
    return ClassificationMetrics(
        auroc=auroc(y_true, score),
        f1=f1, precision=precision, recall=recall,
        accuracy=accuracy(y_true, pred_pos),
        ece=expected_calibration_error(y_true, score, n_bins=n_bins),
        brier=brier_score(y_true, score),
    )
