"""
Client: the unit of federation. One Client = one subject's local data,
already partitioned into contiguous train/calib/test blocks. This is the
common interface both the synthetic generator and the AFDB loader produce,
so everything downstream (FL server, conformal aggregation, evaluation) is
agnostic to where the data came from.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from qsrnd.data.splits import contiguous_block_split


@dataclass
class Client:
    client_id: str
    features: np.ndarray        # (n_epochs, n_features)
    true_burden: np.ndarray     # (n_epochs,)
    train_idx: np.ndarray
    calib_idx: np.ndarray
    test_idx: np.ndarray
    # Optional group label (e.g. device type, site, or age band) used for
    # group-conditional (Mondrian) conformal coverage. None = ungrouped, which
    # falls back to the single global q-hat. Kept last with a default so every
    # existing Client(...) construction stays valid.
    group: str | None = None

    @property
    def n_epochs(self) -> int:
        return len(self.true_burden)

    def split(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        idx = {"train": self.train_idx, "calib": self.calib_idx, "test": self.test_idx}[name]
        return self.features[idx], self.true_burden[idx]


def build_clients_from_arrays(
    client_ids: list[str],
    features_by_client: list[np.ndarray],
    burden_by_client: list[np.ndarray],
    *,
    groups: list[str] | None = None,
    train_frac: float = 0.6,
    calib_frac: float = 0.2,
    min_per_split: int = 3,
) -> list[Client]:
    if groups is not None and len(groups) != len(client_ids):
        raise ValueError("groups, if given, must be one label per client")
    clients = []
    for i, (cid, feats, burden) in enumerate(zip(client_ids, features_by_client, burden_by_client)):
        if len(feats) != len(burden):
            raise ValueError(f"{cid}: features/burden length mismatch")
        split = contiguous_block_split(
            len(burden), train_frac=train_frac, calib_frac=calib_frac,
            min_per_split=min_per_split,
        )
        grp = groups[i] if groups is not None else None
        clients.append(Client(cid, feats, burden, split.train, split.calib, split.test, group=grp))
    return clients
