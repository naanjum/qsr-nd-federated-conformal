"""
Shared correctness assertions used across the codebase.

These exist because this project has twice shipped a silent bug that inflated
false-positive rates (see docs/DECISIONS.md) - assertions here are the
enforcement layer that makes the same class of mistake loud instead of quiet.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np


class LeakageError(RuntimeError):
    """Raised when two data partitions that must be disjoint are not."""


def assert_disjoint(a: Iterable, b: Iterable, *, context: str = "") -> None:
    sa, sb = set(a), set(b)
    overlap = sa & sb
    if overlap:
        raise LeakageError(
            f"{context}: {len(overlap)} overlapping id(s) between partitions "
            f"that must be disjoint, e.g. {sorted(overlap)[:5]}"
        )


def assert_subject_disjoint_splits(*subject_arrays: np.ndarray, names: list[str] | None = None) -> None:
    """Pairwise-checks that no subject id appears in more than one split."""
    names = names or [f"split_{i}" for i in range(len(subject_arrays))]
    for i in range(len(subject_arrays)):
        for j in range(i + 1, len(subject_arrays)):
            assert_disjoint(
                np.unique(subject_arrays[i]),
                np.unique(subject_arrays[j]),
                context=f"{names[i]} vs {names[j]}",
            )


def assert_no_nan(x: np.ndarray, *, context: str = "") -> None:
    if not np.isfinite(x).all():
        n_bad = (~np.isfinite(x)).sum()
        raise ValueError(f"{context}: {n_bad} non-finite value(s) found")


def assert_probability_like(x: np.ndarray, *, context: str = "", tol: float = 1e-6) -> None:
    if np.any(x < -tol) or np.any(x > 1 + tol):
        raise ValueError(f"{context}: values outside [0,1]: min={x.min()}, max={x.max()}")
