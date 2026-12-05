"""
RR-interval feature extraction for real ECG data.

Deliberately separated from label computation (qsrnd.data.rhythm): burden
labels are derived ONLY from clinician rhythm annotations, features are
derived ONLY from raw beat timing. Mixing the two would let the feature
extractor "see" the label it is trying to predict and manufacture an
optimistic result out of a circular pipeline - the exact failure mode this
project's earlier synthetic-data generator had, and the reason FluxEntwineNet
work was paused until this project was re-scoped onto real, non-circular
data.
"""
from __future__ import annotations

import numpy as np


def rr_series_from_beats(beat_samples: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """
    beat_samples : ascending sample indices of detected beats (QRS marks).
    Returns (rr_seconds, rr_end_sample): RR interval durations and the sample
    index at which each interval ENDS (i.e. the later beat), so an RR value
    can be placed in time.
    """
    beat_samples = np.asarray(beat_samples, dtype=np.float64)
    if len(beat_samples) < 2:
        return np.zeros(0), np.zeros(0, dtype=np.int64)
    rr = np.diff(beat_samples) / fs
    return rr, beat_samples[1:].astype(np.int64)


def epoch_rr_features(
    rr_seconds: np.ndarray,
    rr_end_sample: np.ndarray,
    epoch_start: int,
    epoch_end: int,
    *,
    n_subwindows: int = 5,
    min_beats_per_subwindow: int = 3,
) -> np.ndarray | None:
    """
    Feature vector for ONE epoch, built from RR intervals whose ending beat
    falls in [epoch_start, epoch_end). Splits the epoch into `n_subwindows`
    equal sub-blocks and computes RR mean/CV per sub-block, then aggregates
    across sub-blocks - capturing variability-of-variability, which is what
    distinguishes a steady sinus epoch from one with intermittent AF.

    Returns None if too few beats fall in the epoch to trust the statistics
    (rather than silently returning a feature vector built on 1-2 beats).
    """
    in_epoch = (rr_end_sample >= epoch_start) & (rr_end_sample < epoch_end)
    rr = rr_seconds[in_epoch]
    ends = rr_end_sample[in_epoch]
    if len(rr) < n_subwindows * min_beats_per_subwindow:
        return None

    edges = np.linspace(epoch_start, epoch_end, n_subwindows + 1)
    sub_means, sub_cvs, sub_counts = [], [], []
    for i in range(n_subwindows):
        m = (ends >= edges[i]) & (ends < edges[i + 1])
        block = rr[m]
        if len(block) < min_beats_per_subwindow:
            sub_means.append(np.nan)
            sub_cvs.append(np.nan)
            sub_counts.append(len(block))
            continue
        mu = block.mean()
        sd = block.std()
        sub_means.append(mu)
        sub_cvs.append(sd / mu if mu > 1e-9 else np.nan)
        sub_counts.append(len(block))

    sub_means = np.asarray(sub_means)
    sub_cvs = np.asarray(sub_cvs)
    valid = ~np.isnan(sub_means)
    if valid.sum() < max(2, n_subwindows // 2):
        return None

    rmssd = np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else 0.0
    pnn50 = float(np.mean(np.abs(np.diff(rr)) > 0.05)) if len(rr) > 1 else 0.0

    return np.array([
        np.nanmean(sub_means), np.nanstd(sub_means),
        np.nanmean(sub_cvs), np.nanstd(sub_cvs),
        rr.mean(), rr.std(), rr.std() / rr.mean() if rr.mean() > 1e-9 else 0.0,
        rmssd, pnn50, float(len(rr)),
    ])


N_RR_FEATURES = 10
