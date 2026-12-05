import numpy as np
import pytest

from qsrnd.utils.validation import (
    LeakageError,
    assert_disjoint,
    assert_no_nan,
    assert_probability_like,
    assert_subject_disjoint_splits,
)


def test_assert_disjoint_passes_on_disjoint_sets():
    assert_disjoint([1, 2, 3], [4, 5, 6])  # should not raise


def test_assert_disjoint_raises_on_overlap():
    with pytest.raises(LeakageError):
        assert_disjoint([1, 2, 3], [3, 4, 5])


def test_assert_subject_disjoint_splits_raises_on_any_pair_overlap():
    a = np.array(["S1", "S2"])
    b = np.array(["S3", "S4"])
    c = np.array(["S2", "S5"])  # overlaps with a
    with pytest.raises(LeakageError):
        assert_subject_disjoint_splits(a, b, c, names=["train", "calib", "test"])


def test_assert_subject_disjoint_splits_passes_when_clean():
    a = np.array(["S1", "S1", "S2"])
    b = np.array(["S3"])
    c = np.array(["S4", "S5"])
    assert_subject_disjoint_splits(a, b, c)


def test_assert_no_nan_raises_on_nan():
    with pytest.raises(ValueError):
        assert_no_nan(np.array([1.0, np.nan, 3.0]))


def test_assert_no_nan_raises_on_inf():
    with pytest.raises(ValueError):
        assert_no_nan(np.array([1.0, np.inf, 3.0]))


def test_assert_no_nan_passes_on_clean_array():
    assert_no_nan(np.array([1.0, 2.0, 3.0]))


def test_assert_probability_like_passes_in_range():
    assert_probability_like(np.array([0.0, 0.5, 1.0]))


def test_assert_probability_like_raises_out_of_range():
    with pytest.raises(ValueError):
        assert_probability_like(np.array([0.0, 1.5]))
