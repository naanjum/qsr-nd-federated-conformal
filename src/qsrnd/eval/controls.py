"""
Known-answer coverage controls.

The property under test is the defining guarantee of conformal prediction:
marginal coverage should sit at approximately 1-alpha REGARDLESS of how
informative the underlying quantile regressor is - a badly-fit model
produces wide intervals, not undercovering ones. If varying signal_strength
across the synthetic generator's full range changes empirical coverage but
not width, the conformal calibration step (not the regressor) is broken, and
nothing built on top of it should be trusted.
"""
from __future__ import annotations

from qsrnd.data.client import Client, build_clients_from_arrays
from qsrnd.data.synthetic import make_synthetic_clients
from qsrnd.utils.seeding import child_seed


def make_validation_clients(
    *,
    n_clients: int = 20,
    n_epochs_per_client: int = 60,
    windows_per_epoch: int = 20,
    signal_strength: float = 0.85,
    seed: int = 0,
) -> list[Client]:
    raw = make_synthetic_clients(
        n_clients=n_clients, n_epochs_per_client=n_epochs_per_client,
        windows_per_epoch=windows_per_epoch, signal_strength=signal_strength, seed=seed,
    )
    return build_clients_from_arrays(
        [c.client_id for c in raw], [c.features for c in raw], [c.true_burden for c in raw],
    )


def make_grouped_validation_clients(
    group_specs: list[tuple[str, int, float]],
    *,
    n_epochs_per_client: int = 80,
    windows_per_epoch: int = 20,
    seed: int = 0,
) -> list[Client]:
    """Build a cohort split into named groups of differing regressor quality.

    ``group_specs`` is a list of (group_name, n_clients, signal_strength). A
    group with low signal_strength has larger conformity scores, so a single
    global q-hat (dominated by the larger/easier groups) under-covers it -
    which is exactly the marginal-coverage blind spot that group-conditional
    (Mondrian) calibration is meant to fix. This builder is the known-answer
    fixture for that claim.
    """
    ids, feats, burden, groups = [], [], [], []
    for gname, n_clients, signal in group_specs:
        raw = make_synthetic_clients(
            n_clients=n_clients, n_epochs_per_client=n_epochs_per_client,
            windows_per_epoch=windows_per_epoch, signal_strength=signal,
            seed=child_seed(seed, "group", gname), group=gname,
            client_id_prefix=f"{gname}_",
        )
        for c in raw:
            ids.append(c.client_id)
            feats.append(c.features)
            burden.append(c.true_burden)
            groups.append(gname)
    return build_clients_from_arrays(ids, feats, burden, groups=groups)
