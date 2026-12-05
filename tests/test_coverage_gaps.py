"""
Targeted tests for defensive/edge-case branches identified by a coverage
report as untested. Each test here documents WHY the branch exists, not just
that it exists - closing a coverage gap is only useful if the test actually
exercises a real failure mode.
"""
import numpy as np
import pytest

from qsrnd.data.client import Client
from qsrnd.data.rhythm import dense_rhythm_mask
from qsrnd.data.rr_features import epoch_rr_features, rr_series_from_beats
from qsrnd.eval.pipeline import ExperimentConfig, run_experiment
from qsrnd.fl.communication import WeightedSample, capped_report, weighted_quantile
from qsrnd.fl.server import run_federated_training
from qsrnd.models.quantile_model import QuantileLinearModel
from qsrnd.utils.config import experiment_config_from_dict, load_config
from qsrnd.utils.io import load_json, save_json


# ---- rhythm.py: change_sample beyond n_samples is skipped, not crashed ----
def test_dense_rhythm_mask_change_sample_beyond_n_samples_is_skipped():
    mask = dense_rhythm_mask(
        change_samples=np.array([0, 50, 1000]),  # 1000 is beyond n_samples=100
        change_labels=["(AFIB", "(N", "(AFIB"],
        n_samples=100,
    )
    assert (mask[0:50] == 1).all()
    assert (mask[50:100] == 0).all()  # the out-of-range change never applied


# ---- rr_features.py: beats unevenly distributed across sub-windows ----
def test_epoch_rr_features_returns_feature_when_exactly_at_valid_subwindow_boundary():
    """15 total beats (passes the overall-count gate) crammed into 2 of 5
    sub-windows (8 and 7) - the other 3 sub-windows get NaN stats (lines
    marking too-few-beats-in-subwindow), but valid.sum()==2 meets the
    max(2, n_subwindows//2) floor, so a feature vector IS still returned."""
    fs = 100.0
    rr_block1 = np.full(8, 0.5)
    rr_block2 = np.full(7, 0.5)
    ends1 = np.cumsum(rr_block1) * fs               # land in [0, 20% of epoch)
    ends2 = 1000 + np.cumsum(rr_block2) * fs         # land in [20%, 40%) of epoch
    rr = np.concatenate([rr_block1, rr_block2])
    ends = np.concatenate([ends1, ends2]).astype(np.int64)
    feat = epoch_rr_features(rr, ends, 0, 5000, n_subwindows=5, min_beats_per_subwindow=3)
    assert feat is not None


def test_epoch_rr_features_returns_none_when_beats_concentrated_in_one_subwindow():
    """16 beats all landing in a single sub-window: valid.sum()==1, below the
    max(2, n_subwindows//2)=2 floor, so the epoch is dropped even though the
    overall beat COUNT alone would have passed the first-stage gate."""
    fs = 100.0
    rr = np.full(16, 0.1)
    ends = (np.cumsum(rr) * fs).astype(np.int64)  # all land in [0, 20%) of epoch
    feat = epoch_rr_features(rr, ends, 0, 5000, n_subwindows=5, min_beats_per_subwindow=3)
    assert feat is None


def test_rr_series_and_features_integration_smoke():
    beats = np.arange(0, 20) * 80
    rr, ends = rr_series_from_beats(beats, 100.0)
    feat = epoch_rr_features(rr, ends, 0, beats[-1] + 1, n_subwindows=5, min_beats_per_subwindow=3)
    assert feat is not None


# ---- io.py: round trip through disk, including numpy-typed values ----
def test_save_and_load_json_roundtrip(tmp_path):
    obj = {"a": 1, "b": [1, 2, 3], "c": {"nested": True}}
    path = tmp_path / "out.json"
    save_json(path, obj)
    loaded = load_json(path)
    assert loaded == obj


def test_save_json_serializes_numpy_types(tmp_path):
    obj = {
        "arr": np.array([1.0, 2.0, 3.0]),
        "int": np.int64(5),
        "float": np.float64(1.5),
    }
    path = tmp_path / "out.json"
    save_json(path, obj)
    loaded = load_json(path)
    assert loaded == {"arr": [1.0, 2.0, 3.0], "int": 5, "float": 1.5}


def test_save_json_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "dir" / "out.json"
    save_json(path, {"x": 1})
    assert path.exists()


# ---- config.py: YAML -> ExperimentConfig ----
def test_load_config_and_build_experiment_config(tmp_path):
    yaml_text = """
experiment:
  alpha: 0.2
  n_rounds: 5
  n_local_epochs: 3
  lr: 0.01
  l2: 0.0
  dropout_rate: 0.1
  calib_dropout_rate: null
  comm_cap: null
  min_test_epochs: 2
  seed: 1
"""
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml_text)
    cfg = load_config(path)
    exp_config = experiment_config_from_dict(cfg["experiment"])
    assert exp_config.alpha == 0.2
    assert exp_config.n_rounds == 5
    assert exp_config.dropout_rate == 0.1


def test_experiment_config_from_dict_applies_overrides():
    base = {"alpha": 0.1, "n_rounds": 5, "n_local_epochs": 3, "lr": 0.05, "l2": 0.0,
            "dropout_rate": 0.0, "calib_dropout_rate": None, "comm_cap": None,
            "min_test_epochs": 2, "seed": 0}
    exp_config = experiment_config_from_dict(base, dropout_rate=0.5, seed=99)
    assert exp_config.dropout_rate == 0.5
    assert exp_config.seed == 99
    assert exp_config.alpha == 0.1  # untouched fields preserved


# ---- communication.py: defensive guards ----
def test_capped_report_rejects_nonpositive_cap():
    with pytest.raises(ValueError):
        capped_report(np.array([1.0, 2.0, 3.0]), cap=0)


def test_weighted_quantile_rejects_empty_sample():
    with pytest.raises(ValueError):
        weighted_quantile(WeightedSample(np.zeros(0), np.zeros(0)), 0.5)


def test_weighted_quantile_rejects_zero_total_weight():
    with pytest.raises(ValueError):
        weighted_quantile(WeightedSample(np.array([1.0, 2.0]), np.array([0.0, 0.0])), 0.5)


# ---- server.py: defensive guards and partial-participation edge cases ----
def test_run_federated_training_rejects_empty_client_list():
    model = QuantileLinearModel(0.1, 0.9)
    with pytest.raises(ValueError):
        run_federated_training([], model, n_rounds=1)


def test_run_federated_training_skips_client_with_empty_train_split():
    """A client with zero training epochs (e.g. a real AFDB record with
    almost no usable data) must be silently skipped in the FedAvg average,
    not crash the round."""
    normal = Client(
        "NORMAL", np.random.default_rng(0).normal(size=(20, 3)),
        np.random.default_rng(0).random(20),
        train_idx=np.arange(15), calib_idx=np.arange(15, 18), test_idx=np.arange(18, 20),
    )
    empty_train = Client(
        "EMPTY_TRAIN", np.zeros((5, 3)), np.zeros(5),
        train_idx=np.array([], dtype=int), calib_idx=np.array([0, 1]), test_idx=np.array([2, 3, 4]),
    )
    model = QuantileLinearModel(0.1, 0.9)
    result = run_federated_training([normal, empty_train], model, n_rounds=3, dropout_rate=0.0, seed=0)
    assert np.isfinite(result.weights.w_lo).all()
    assert np.isfinite(result.weights.w_hi).all()


def test_run_federated_training_all_clients_drop_in_some_round_does_not_crash():
    """With min_participants=0 and dropout_rate very high, some round may
    legitimately have zero participants. The server must log a zero-
    participant round and continue, not crash."""
    rng = np.random.default_rng(0)
    clients = [
        Client(f"C{i}", rng.normal(size=(20, 2)), rng.random(20),
              train_idx=np.arange(12), calib_idx=np.arange(12, 16), test_idx=np.arange(16, 20))
        for i in range(3)
    ]
    model = QuantileLinearModel(0.1, 0.9)
    found_zero_round = False
    for seed in range(20):
        result = run_federated_training(
            clients, model, n_rounds=10, dropout_rate=0.999, seed=seed, min_participants=0,
        )
        if any(rl.n_participants == 0 for rl in result.round_logs):
            found_zero_round = True
            break
    assert found_zero_round, "expected at least one zero-participant round across seeds at dropout=0.999"


# ---- pipeline.py: client with no test data is skipped in evaluation ----
def test_run_experiment_skips_client_with_empty_test_split():
    rng = np.random.default_rng(0)
    normal = Client(
        "NORMAL", rng.normal(size=(30, 2)), rng.random(30),
        train_idx=np.arange(18), calib_idx=np.arange(18, 24), test_idx=np.arange(24, 30),
    )
    no_test = Client(
        "NO_TEST", rng.normal(size=(10, 2)), rng.random(10),
        train_idx=np.arange(6), calib_idx=np.arange(6, 10), test_idx=np.array([], dtype=int),
    )
    config = ExperimentConfig(n_rounds=5, n_local_epochs=5, min_test_epochs=1, seed=0)
    result = run_experiment([normal, no_test], config)
    assert "NO_TEST" not in result.per_client
    assert result.marginal.n == 6  # only NORMAL's test split contributes
