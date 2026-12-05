import numpy as np

from qsrnd.data.rr_features import (
    N_RR_FEATURES,
    epoch_rr_features,
    rr_series_from_beats,
)


def test_rr_series_from_beats_basic():
    fs = 100.0
    beats = np.array([0, 100, 200, 350])  # RR = 1.0s, 1.0s, 1.5s
    rr, ends = rr_series_from_beats(beats, fs)
    assert np.allclose(rr, [1.0, 1.0, 1.5])
    assert np.array_equal(ends, [100, 200, 350])


def test_rr_series_from_beats_too_few_beats():
    rr, ends = rr_series_from_beats(np.array([0]), 100.0)
    assert len(rr) == 0 and len(ends) == 0


def test_epoch_rr_features_returns_none_with_too_few_beats():
    fs = 100.0
    beats = np.arange(0, 10) * 100  # only ~9 RR intervals total
    rr, ends = rr_series_from_beats(beats, fs)
    feat = epoch_rr_features(rr, ends, 0, 100000, n_subwindows=5, min_beats_per_subwindow=3)
    assert feat is None  # 9 intervals < 5*3=15 required


def test_epoch_rr_features_regular_rhythm_low_cv():
    """A perfectly regular beat train should produce near-zero coefficient
    of variation in RR - a sanity check that the feature actually reflects
    rhythm regularity, since that is the entire point of using it to predict
    AF burden."""
    fs = 250.0
    beat_interval_samples = 200  # constant 0.8s RR
    beats = np.arange(0, 200) * beat_interval_samples
    rr, ends = rr_series_from_beats(beats, fs)
    epoch_end = beats[-1] + 1
    feat = epoch_rr_features(rr, ends, 0, epoch_end, n_subwindows=5, min_beats_per_subwindow=3)
    assert feat is not None
    assert feat.shape == (N_RR_FEATURES,)
    mean_cv = feat[2]
    assert mean_cv < 1e-6


def test_epoch_rr_features_irregular_rhythm_higher_cv():
    """An irregular beat train (simulated AF-like RR jitter) should show
    materially higher CV than the regular case above."""
    rng = np.random.default_rng(0)
    fs = 250.0
    base = 0.8
    rr_irregular = base + rng.normal(0, 0.25, size=200).clip(-0.5, 0.5)
    beat_samples = np.concatenate([[0], np.cumsum(rr_irregular) * fs]).astype(np.int64)
    rr, ends = rr_series_from_beats(beat_samples, fs)
    epoch_end = beat_samples[-1] + 1
    feat_irregular = epoch_rr_features(rr, ends, 0, epoch_end, n_subwindows=5, min_beats_per_subwindow=3)

    beats_regular = np.arange(0, 200) * int(base * fs)
    rr_r, ends_r = rr_series_from_beats(beats_regular, fs)
    feat_regular = epoch_rr_features(rr_r, ends_r, 0, beats_regular[-1] + 1,
                                      n_subwindows=5, min_beats_per_subwindow=3)

    assert feat_irregular is not None and feat_regular is not None
    assert feat_irregular[2] > feat_regular[2]  # mean CV higher under irregularity
