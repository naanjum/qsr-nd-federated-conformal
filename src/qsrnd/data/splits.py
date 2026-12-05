"""
Within-client train/calibration/test partitioning.

Epochs are temporally autocorrelated (AF burden drifts slowly), so a random
shuffle-split would let train and calibration windows sit minutes apart and
leak information through that autocorrelation. Splits here are CONTIGUOUS
BLOCKS in time order: train gets the earliest block, calibration the middle
block, test the latest block. This is the within-subject analogue of the
project's existing subject-disjoint discipline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockSplit:
    train: np.ndarray   # epoch indices, contiguous, earliest in time
    calib: np.ndarray   # epoch indices, contiguous, held out from training
    test: np.ndarray    # epoch indices, contiguous, latest in time


def contiguous_block_split(
    n_epochs: int,
    *,
    train_frac: float = 0.6,
    calib_frac: float = 0.2,
    min_per_split: int = 3,
) -> BlockSplit:
    if train_frac + calib_frac >= 1.0:
        raise ValueError("train_frac + calib_frac must leave room for a test split")
    n_train = max(min_per_split, round(n_epochs * train_frac))
    n_calib = max(min_per_split, round(n_epochs * calib_frac))
    if n_train + n_calib + min_per_split > n_epochs:
        raise ValueError(
            f"n_epochs={n_epochs} too small for train_frac={train_frac}, "
            f"calib_frac={calib_frac}, min_per_split={min_per_split}"
        )
    idx = np.arange(n_epochs)
    train = idx[:n_train]
    calib = idx[n_train:n_train + n_calib]
    test = idx[n_train + n_calib:]
    assert len(set(train) & set(calib)) == 0
    assert len(set(train) & set(test)) == 0
    assert len(set(calib) & set(test)) == 0
    return BlockSplit(train, calib, test)
