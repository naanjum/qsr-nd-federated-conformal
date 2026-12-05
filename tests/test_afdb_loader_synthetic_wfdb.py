"""
Exercises the real-data code path (wfdb.rdsamp / wfdb.rdann -> rhythm mask ->
RR features -> Client) WITHOUT needing network access to PhysioNet: this test
writes its own tiny wfdb record with known rhythm-change annotations and
known beat annotations, then checks that the loader recovers the exact
burden values that follow from those annotations by construction.

Requires the optional `wfdb` dependency (pip install -e .[afdb]).
"""
import numpy as np
import pytest

wfdb = pytest.importorskip("wfdb")

from qsrnd.data.afdb_loader import load_afdb_record


@pytest.fixture
def synthetic_record(tmp_path):
    fs = 100.0
    n = 200_000  # 2000 s
    rng = np.random.default_rng(0)
    sig = rng.normal(0, 0.01, size=(n, 2))  # near-flat "ECG", content irrelevant to this test

    record_name = "synthtest"
    wfdb.wrsamp(
        record_name, fs=fs, units=["mV", "mV"], sig_name=["I", "II"],
        p_signal=sig, fmt=["16", "16"], write_dir=str(tmp_path),
    )

    # Known rhythm plan (500s = 50000-sample epochs at fs=100):
    #   epoch 0 [0, 50000):        all AFIB   -> burden 1.0
    #   epoch 1 [50000, 100000):   all normal -> burden 0.0
    #   epoch 2 [100000, 150000):  half AFIB, half normal -> burden 0.5
    #   epoch 3 [150000, 200000):  all AFIB   -> burden 1.0
    change_samples = np.array([0, 50000, 100000, 125000, 150000])
    labels = ["(AFIB", "(N", "(AFIB", "(N", "(AFIB"]
    wfdb.wrann(
        record_name, "atr", sample=change_samples, symbol=["+"] * len(change_samples),
        aux_note=labels, write_dir=str(tmp_path),
    )

    # Regular beats every 0.8s (80 samples) - unrelated to rhythm content;
    # this test checks label correctness, not feature-burden correlation.
    beats = np.arange(0, n, 80)
    wfdb.wrann(record_name, "qrs", sample=beats, symbol=["N"] * len(beats), write_dir=str(tmp_path))

    return str(tmp_path / record_name), fs


def test_afdb_loader_recovers_known_burden_from_annotations(synthetic_record):
    record_path, fs = synthetic_record
    client = load_afdb_record(
        record_path, fs=fs, epoch_s=500.0, min_labelled_fraction=0.5,
        n_subwindows=5, min_beats_per_subwindow=3,
        train_frac=0.5, calib_frac=0.25, min_per_split=1,
    )
    assert client is not None
    assert client.n_epochs == 4
    assert np.allclose(client.true_burden, [1.0, 0.0, 0.5, 1.0])
    assert np.isfinite(client.features).all()
    assert client.features.shape[0] == 4


def test_afdb_loader_returns_none_when_too_few_epochs_for_split(synthetic_record):
    record_path, fs = synthetic_record
    # min_per_split=3 needs >= 9 epochs total; this record only has 4.
    client = load_afdb_record(
        record_path, fs=fs, epoch_s=500.0, min_per_split=3,
    )
    assert client is None


def test_afdb_loader_client_id_matches_record_basename(synthetic_record):
    record_path, fs = synthetic_record
    client = load_afdb_record(
        record_path, fs=fs, epoch_s=500.0, train_frac=0.5, calib_frac=0.25, min_per_split=1,
    )
    assert client.client_id == "synthtest"
