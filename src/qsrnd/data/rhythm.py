"""
Rhythm-annotation utilities: turning a sparse list of rhythm-change events
into a dense per-sample label, and dense labels into epoch-level AF burden.

Kept separate from any wfdb I/O so it can be unit-tested with plain arrays.
"""
from __future__ import annotations

import numpy as np

AF_RHYTHMS = frozenset({"(AFIB", "(AFL"})
NON_AF_RHYTHMS = frozenset({"(N", "(J"})


def dense_rhythm_mask(
    change_samples: np.ndarray,
    change_labels: list[str],
    n_samples: int,
    *,
    af_rhythms: frozenset[str] = AF_RHYTHMS,
    non_af_rhythms: frozenset[str] = NON_AF_RHYTHMS,
) -> np.ndarray:
    """
    Expand sparse rhythm-change annotations into a dense per-sample int8
    label: 1 = AF/AFL, 0 = sinus/junctional, -1 = unlabelled/other rhythm.

    change_samples : sample index of each rhythm-change event, ascending.
    change_labels  : rhythm annotation string at each change point.
    """
    if len(change_samples) != len(change_labels):
        raise ValueError("change_samples and change_labels must have equal length")
    mask = np.full(n_samples, -1, dtype=np.int8)
    for i, start in enumerate(change_samples):
        end = int(change_samples[i + 1]) if i + 1 < len(change_samples) else n_samples
        start = int(start)
        if start >= n_samples:
            continue
        end = min(end, n_samples)
        label = change_labels[i]
        if label in af_rhythms:
            mask[start:end] = 1
        elif label in non_af_rhythms:
            mask[start:end] = 0
    return mask


def epoch_burden(
    mask: np.ndarray,
    epoch_len_samples: int,
    *,
    min_labelled_fraction: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reduce a dense rhythm mask to one burden value per non-overlapping epoch.

    burden[e] = fraction of LABELLED samples in epoch e that are AF.
    Epochs where fewer than `min_labelled_fraction` of samples carry a label
    at all are dropped (kept=False) rather than assigned a burden computed
    from a small, unrepresentative labelled subset.

    Returns (burden, kept) both of length n_epochs = n_samples // epoch_len.
    """
    n_samples = len(mask)
    n_epochs = n_samples // epoch_len_samples
    if n_epochs == 0:
        return np.zeros(0), np.zeros(0, dtype=bool)

    trimmed = mask[: n_epochs * epoch_len_samples].reshape(n_epochs, epoch_len_samples)
    labelled = trimmed >= 0
    labelled_frac = labelled.mean(axis=1)
    kept = labelled_frac >= min_labelled_fraction

    burden = np.zeros(n_epochs, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        af_counts = (trimmed == 1).sum(axis=1)
        labelled_counts = labelled.sum(axis=1)
        valid = labelled_counts > 0
        burden[valid] = af_counts[valid] / labelled_counts[valid]
    return burden, kept
