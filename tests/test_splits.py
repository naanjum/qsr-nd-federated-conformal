import numpy as np
import pytest

from qsrnd.data.splits import contiguous_block_split


def test_contiguous_block_split_basic_proportions():
    split = contiguous_block_split(100, train_frac=0.6, calib_frac=0.2, min_per_split=3)
    assert len(split.train) == 60
    assert len(split.calib) == 20
    assert len(split.test) == 20


def test_contiguous_block_split_is_disjoint_and_covers_all_indices():
    split = contiguous_block_split(97, train_frac=0.6, calib_frac=0.2, min_per_split=3)
    all_idx = np.concatenate([split.train, split.calib, split.test])
    assert len(all_idx) == 97
    assert len(set(all_idx.tolist())) == 97  # no duplicates


def test_contiguous_block_split_is_time_ordered():
    split = contiguous_block_split(30, train_frac=0.6, calib_frac=0.2, min_per_split=3)
    assert split.train.max() < split.calib.min()
    assert split.calib.max() < split.test.min()


def test_contiguous_block_split_too_small_raises():
    with pytest.raises(ValueError):
        contiguous_block_split(5, train_frac=0.6, calib_frac=0.2, min_per_split=3)


def test_contiguous_block_split_invalid_fractions_raise():
    with pytest.raises(ValueError):
        contiguous_block_split(100, train_frac=0.7, calib_frac=0.4)
