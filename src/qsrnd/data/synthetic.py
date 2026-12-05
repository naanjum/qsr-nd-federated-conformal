"""
Synthetic multi-client AF-burden generator with KNOWN ground truth.

Purpose: before any coverage claim is trusted on real AFDB data, the
federated + conformal pipeline must first reproduce the right answer on data
where the truth is fixed by construction. This module is the source of that
ground truth, mirroring the two-stage design of the real pipeline:

  stage 1 (per-window):  each epoch contains `windows_per_epoch` binary
                          AF/non-AF windows drawn from a per-epoch true
                          burden probability. A simulated noisy detector
                          produces a predicted AF-probability per window
                          (signal_strength controls how informative it is).
  stage 2 (per-epoch):   summary statistics of the window-level predicted
                          probabilities become the regression features;
                          the true epoch burden (mean of the TRUE window
                          labels, not the noisy predictions) is the
                          regression target the conformal interval must
                          cover.

Client (subject) heterogeneity is real, not smoothed away: each client gets
its own AF-prevalence process and its own detector-noise level, matching the
per-subject prevalence spread already observed on AFDB (roughly 0.18-0.75).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsrnd.utils.seeding import child_seed, make_rng


@dataclass
class SyntheticClientData:
    client_id: str
    features: np.ndarray       # (n_epochs, n_features)
    true_burden: np.ndarray    # (n_epochs,) ground truth in [0, 1]
    n_windows: np.ndarray      # (n_epochs,) windows contributing to each epoch
    group: str | None = None   # optional group tag (device/site/age band)


def _epoch_features(window_probs: np.ndarray) -> np.ndarray:
    """Summary statistics of per-window predicted AF probabilities -> the
    regression feature vector for one epoch. Kept simple and interpretable
    on purpose: this is a proof-of-concept regression target, not a
    representation-learning contribution."""
    p = window_probs
    return np.array([
        p.mean(), p.std(), np.median(p),
        np.quantile(p, 0.1), np.quantile(p, 0.9),
        (p > 0.5).mean(),          # fraction of windows flagged AF
        len(p),
    ])


N_FEATURES = 7


def make_synthetic_clients(
    n_clients: int = 20,
    n_epochs_per_client: int = 60,
    windows_per_epoch: int = 20,
    *,
    seed: int = 0,
    signal_strength: float = 0.85,
    prevalence_alpha: float = 2.0,
    prevalence_beta: float = 3.0,
    group: str | None = None,
    client_id_prefix: str = "SYN",
) -> list[SyntheticClientData]:
    """
    signal_strength in [0, 1]: 1.0 = detector predictions perfectly reveal
    the true window label; 0.0 = detector predictions are pure noise,
    independent of the true label. Sweeping this is how the coverage harness
    is validated at a known, controllable regression-difficulty level.

    ``group`` tags every client produced by this call with one group label,
    and ``client_id_prefix`` keeps IDs unique across groups. Calling this once
    per group with different signal_strength is how the group-conditional
    (Mondrian) coverage harness builds a cohort where marginal coverage can
    look fine while a weak subgroup is under-covered - the exact failure
    group-conditional calibration is meant to catch.
    """
    clients = []
    for c in range(n_clients):
        cid = f"{client_id_prefix}{c:03d}"
        rng = make_rng(child_seed(seed, "client", cid))

        # Per-client AF-prevalence PROCESS: burden probability drifts epoch
        # to epoch (a random walk on the logit scale, clipped), not a single
        # fixed prevalence - this is what makes "true burden" a genuine
        # per-epoch continuous target rather than a per-subject constant.
        base_prev = rng.beta(prevalence_alpha, prevalence_beta)
        logit0 = np.log(base_prev / (1 - base_prev))
        walk = rng.normal(0, 0.25, size=n_epochs_per_client).cumsum()
        logits = np.clip(logit0 + walk - walk.mean(), -4, 4)
        epoch_prev = 1 / (1 + np.exp(-logits))

        # Per-client detector noise: some clients have noisier sensors.
        client_signal = np.clip(signal_strength + rng.normal(0, 0.08), 0.05, 0.99)

        feats = np.zeros((n_epochs_per_client, N_FEATURES))
        true_burden = np.zeros(n_epochs_per_client)
        n_windows_arr = np.full(n_epochs_per_client, windows_per_epoch)

        for e in range(n_epochs_per_client):
            true_labels = rng.random(windows_per_epoch) < epoch_prev[e]
            true_burden[e] = true_labels.mean()

            # Detector prediction: mixture of the true label (informative
            # part) and independent noise (uninformative part), weighted by
            # client_signal. At client_signal=0 predictions carry NO
            # information about true_labels, so features must be
            # unpredictive of true_burden - this is the synthetic analogue
            # of the channel-diagnostic NULL control.
            noise_prob = rng.beta(2, 2, size=windows_per_epoch)
            informative_prob = np.where(
                true_labels, rng.beta(6, 2, size=windows_per_epoch),
                rng.beta(2, 6, size=windows_per_epoch),
            )
            window_probs = client_signal * informative_prob + (1 - client_signal) * noise_prob
            feats[e] = _epoch_features(window_probs)

        clients.append(SyntheticClientData(cid, feats, true_burden, n_windows_arr, group=group))
    return clients
