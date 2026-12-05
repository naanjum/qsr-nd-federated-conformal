"""
Per-round client participation masks.

Deterministic given (seed, round index): reruns with the same seed reproduce
the exact same dropout pattern, which matters for debugging a specific
failing round and for the paper's reproducibility requirements.
"""
from __future__ import annotations

import numpy as np

from qsrnd.utils.seeding import child_seed, make_rng


def round_participation_mask(
    client_ids: list[str],
    round_idx: int,
    dropout_rate: float,
    *,
    seed: int,
    min_participants: int = 2,
) -> np.ndarray:
    """
    Bernoulli(1 - dropout_rate) participation per client, resampled fresh
    each round (independent across rounds - a client that dropped last round
    is not more or less likely to drop this round; correlated/"bursty"
    dropout is a documented extension, not modelled here).

    If the draw leaves fewer than `min_participants` clients (a real risk at
    high dropout_rate with few clients), participants are topped back up by
    re-including the clients that would otherwise be excluded, in a fixed
    deterministic order - a round with zero learning signal is a harness
    failure, not a realistic system event worth measuring.
    """
    if not (0.0 <= dropout_rate < 1.0):
        raise ValueError(f"dropout_rate must be in [0, 1), got {dropout_rate}")
    rng = make_rng(child_seed(seed, "dropout", round_idx))
    keep_prob = 1.0 - dropout_rate
    mask = rng.random(len(client_ids)) < keep_prob
    if mask.sum() < min_participants:
        order = rng.permutation(len(client_ids))
        for i in order:
            if mask.sum() >= min_participants:
                break
            mask[i] = True
    return mask
