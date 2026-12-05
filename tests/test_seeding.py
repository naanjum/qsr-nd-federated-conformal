import numpy as np

from qsrnd.utils.seeding import child_seed, make_rng


def test_make_rng_is_deterministic():
    a = make_rng(42).random(10)
    b = make_rng(42).random(10)
    assert np.array_equal(a, b)


def test_make_rng_different_seeds_differ():
    a = make_rng(1).random(10)
    b = make_rng(2).random(10)
    assert not np.array_equal(a, b)


def test_child_seed_deterministic():
    assert child_seed(0, "a", 1) == child_seed(0, "a", 1)


def test_child_seed_distinguishes_tags():
    s1 = child_seed(0, "client", "S01")
    s2 = child_seed(0, "client", "S02")
    s3 = child_seed(0, "dropout", "S01")
    assert len({s1, s2, s3}) == 3


def test_child_seed_no_round_number_collision():
    """The specific failure mode this function exists to avoid: naive
    base_seed + round_idx arithmetic could alias client 3 round 7 with
    client 7 round 3. Check a batch of tags for accidental collisions."""
    seeds = {child_seed(0, "client", c, "round", r) for c in range(10) for r in range(10)}
    assert len(seeds) == 100
