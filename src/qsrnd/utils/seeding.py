"""
Central determinism utilities.

Every stochastic operation in this codebase (dropout masks, bootstrap
resampling, synthetic data generation, train/calib splits) must derive its
randomness from a `numpy.random.Generator` built here, never from
`np.random.seed` / the legacy global RNG. This makes runs reproducible AND
makes it possible to run independent seeded replicates in parallel without
shared mutable state.
"""
from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Single entry point for RNG creation. Swap the bit generator here if
    ever needed, and every caller in the codebase picks it up."""
    return np.random.default_rng(seed)


_MASK64 = (1 << 64) - 1


def child_seed(base_seed: int, *tags: object) -> int:
    """
    Derive a deterministic child seed from a base seed plus arbitrary tags
    (subject id, round number, component name, ...).

    Using naive `base_seed + round_idx` risks accidental correlation between
    streams (e.g. client 3 round 7 and client 7 round 3 colliding). Hashing
    the full tag tuple avoids that without needing a global counter.

    Implemented with plain Python ints (masked to 64 bits each step) rather
    than numpy.uint64: FNV-1a's multiply-and-wrap is deliberate, but
    numpy raises a RuntimeWarning on the overflow it requires, which would
    otherwise spam every test that touches seeding.
    """
    h = 1469598103934665603  # FNV-1a offset basis
    prime = 1099511628211
    for part in (base_seed, *tags):
        for byte in str(part).encode("utf-8"):
            h = ((h ^ byte) * prime) & _MASK64
    return int(h % (2**31 - 1))
