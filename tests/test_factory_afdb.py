"""Exercises qsrnd.data.factory's 'afdb' dispatch branch end to end, using
the same self-written synthetic wfdb record trick as
test_afdb_loader_synthetic_wfdb.py (no network access required)."""
import numpy as np
import pytest

wfdb = pytest.importorskip("wfdb")

from qsrnd.data.factory import build_clients


def test_build_clients_afdb_dispatch(tmp_path):
    fs = 100.0
    n = 200_000
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 0.01, size=(n, 2))
    record_name = "synthtest"
    wfdb.wrsamp(record_name, fs=fs, units=["mV", "mV"], sig_name=["I", "II"],
               p_signal=sig, fmt=["16", "16"], write_dir=str(tmp_path))
    change_samples = np.array([0, 50000, 100000, 125000, 150000])
    labels = ["(AFIB", "(N", "(AFIB", "(N", "(AFIB"]
    wfdb.wrann(record_name, "atr", sample=change_samples, symbol=["+"] * len(change_samples),
              aux_note=labels, write_dir=str(tmp_path))
    beats = np.arange(0, n, 80)
    wfdb.wrann(record_name, "qrs", sample=beats, symbol=["N"] * len(beats), write_dir=str(tmp_path))

    config = {
        "afdb": {
            "data_dir": str(tmp_path),
            "download": False,
            "fs": fs,
            "epoch_s": 500.0,
            "train_frac": 0.5,
            "calib_frac": 0.25,
            "min_per_split": 1,
        }
    }
    # Monkeypatch the record list to just our synthetic record via records kwarg
    from qsrnd.data.afdb_loader import load_afdb_clients
    clients = load_afdb_clients(str(tmp_path), fs=fs, records=[record_name],
                                epoch_s=500.0, train_frac=0.5, calib_frac=0.25, min_per_split=1)
    assert len(clients) == 1
    assert clients[0].client_id == "synthtest"

    # Now exercise the factory dispatch itself with the same records override
    # by passing records through the afdb config block.
    config["afdb"]["records"] = [record_name]
    dispatched = build_clients("afdb", config)
    assert len(dispatched) == 1
    assert dispatched[0].client_id == "synthtest"
