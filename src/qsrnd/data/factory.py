"""
Single entry point for turning a config dict into a list[Client], regardless
of data source. Scripts call this instead of importing qsrnd.data.synthetic
or qsrnd.data.afdb_loader directly, so adding a third data source later is a
one-function change, not a scattered one.
"""
from __future__ import annotations

from typing import Any

from qsrnd.data.client import Client, build_clients_from_arrays
from qsrnd.data.synthetic import make_synthetic_clients


def build_clients(source: str, config: dict[str, Any]) -> list[Client]:
    if source == "synthetic":
        d = config["data"]
        raw = make_synthetic_clients(
            n_clients=d["n_clients"],
            n_epochs_per_client=d["n_epochs_per_client"],
            windows_per_epoch=d.get("windows_per_epoch", 25),
            signal_strength=d.get("signal_strength", 0.85),
            seed=d.get("seed", 0),
        )
        return build_clients_from_arrays(
            [c.client_id for c in raw], [c.features for c in raw], [c.true_burden for c in raw],
        )

    if source == "afdb":
        from qsrnd.data.afdb_loader import load_afdb_clients

        a = config["afdb"]
        return load_afdb_clients(
            a["data_dir"], fs=a.get("fs", 250.0), records=a.get("records"),
            download=a.get("download", False),
            epoch_s=a.get("epoch_s", 1800.0),
            min_labelled_fraction=a.get("min_labelled_fraction", 0.5),
            n_subwindows=a.get("n_subwindows", 5),
            min_beats_per_subwindow=a.get("min_beats_per_subwindow", 3),
            train_frac=a.get("train_frac", 0.6),
            calib_frac=a.get("calib_frac", 0.2),
            min_per_split=a.get("min_per_split", 3),
        )

    raise ValueError(f"unknown data source: {source!r} (expected 'synthetic' or 'afdb')")
