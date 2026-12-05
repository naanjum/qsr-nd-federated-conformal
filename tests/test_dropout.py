import numpy as np
import pytest

from qsrnd.fl.dropout import round_participation_mask


def test_dropout_rate_zero_all_participate():
    ids = [f"C{i}" for i in range(10)]
    mask = round_participation_mask(ids, round_idx=0, dropout_rate=0.0, seed=0)
    assert mask.all()


def test_dropout_is_deterministic_given_seed_and_round():
    ids = [f"C{i}" for i in range(20)]
    m1 = round_participation_mask(ids, round_idx=3, dropout_rate=0.4, seed=42)
    m2 = round_participation_mask(ids, round_idx=3, dropout_rate=0.4, seed=42)
    assert np.array_equal(m1, m2)


def test_dropout_differs_across_rounds():
    ids = [f"C{i}" for i in range(30)]
    m1 = round_participation_mask(ids, round_idx=0, dropout_rate=0.4, seed=42)
    m2 = round_participation_mask(ids, round_idx=1, dropout_rate=0.4, seed=42)
    assert not np.array_equal(m1, m2)


def test_min_participants_enforced_at_high_dropout():
    ids = [f"C{i}" for i in range(5)]
    mask = round_participation_mask(ids, round_idx=0, dropout_rate=0.99, seed=0, min_participants=3)
    assert mask.sum() >= 3


def test_invalid_dropout_rate_raises():
    with pytest.raises(ValueError):
        round_participation_mask(["A"], 0, dropout_rate=1.0, seed=0)
    with pytest.raises(ValueError):
        round_participation_mask(["A"], 0, dropout_rate=-0.1, seed=0)


def test_average_participation_rate_matches_target_at_scale():
    """Sanity check the Bernoulli draw is unbiased: over many clients at a
    dropout rate that never triggers the min_participants top-up, the
    realized participation fraction should sit close to (1 - dropout_rate)."""
    ids = [f"C{i}" for i in range(2000)]
    mask = round_participation_mask(ids, round_idx=0, dropout_rate=0.3, seed=0, min_participants=1)
    assert abs(mask.mean() - 0.7) < 0.03
