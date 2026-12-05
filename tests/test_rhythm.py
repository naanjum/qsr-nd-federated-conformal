import numpy as np

from qsrnd.data.rhythm import dense_rhythm_mask, epoch_burden


def test_dense_rhythm_mask_basic_expansion():
    # rhythm changes to AFIB at sample 0, back to normal sinus at sample 100,
    # unlabelled "other" rhythm at 250 until the end (n_samples=300)
    mask = dense_rhythm_mask(
        change_samples=np.array([0, 100, 250]),
        change_labels=["(AFIB", "(N", "(SVTA"],
        n_samples=300,
    )
    assert (mask[0:100] == 1).all()
    assert (mask[100:250] == 0).all()
    assert (mask[250:300] == -1).all()


def test_dense_rhythm_mask_mismatched_lengths_raises():
    import pytest
    with pytest.raises(ValueError):
        dense_rhythm_mask(np.array([0, 100]), ["(AFIB"], 200)


def test_dense_rhythm_mask_last_segment_runs_to_end():
    mask = dense_rhythm_mask(np.array([0]), ["(AFIB"], 50)
    assert (mask == 1).all()


def test_epoch_burden_known_fraction():
    # epoch of length 100: first 30 samples AF, next 70 non-AF -> burden 0.30
    mask = np.concatenate([np.ones(30, dtype=np.int8), np.zeros(70, dtype=np.int8)])
    burden, kept = epoch_burden(mask, epoch_len_samples=100, min_labelled_fraction=0.5)
    assert kept[0]
    assert np.isclose(burden[0], 0.30)


def test_epoch_burden_drops_epoch_with_too_few_labels():
    # only 10% of the epoch is labelled at all -> below 0.5 threshold -> dropped
    mask = np.concatenate([np.ones(10, dtype=np.int8), np.full(90, -1, dtype=np.int8)])
    _burden, kept = epoch_burden(mask, epoch_len_samples=100, min_labelled_fraction=0.5)
    assert not kept[0]


def test_epoch_burden_ignores_unlabelled_samples_in_fraction():
    # 50 labelled samples (all AF) + 50 unlabelled -> labelled_frac=0.5 (kept,
    # boundary case), burden computed over LABELLED samples only -> 1.0, not 0.5
    mask = np.concatenate([np.ones(50, dtype=np.int8), np.full(50, -1, dtype=np.int8)])
    burden, kept = epoch_burden(mask, epoch_len_samples=100, min_labelled_fraction=0.5)
    assert kept[0]
    assert np.isclose(burden[0], 1.0)


def test_epoch_burden_multiple_epochs_and_remainder_trimmed():
    mask = np.concatenate([
        np.zeros(100, dtype=np.int8),          # epoch 0: burden 0.0
        np.ones(100, dtype=np.int8),           # epoch 1: burden 1.0
        np.zeros(30, dtype=np.int8),           # remainder, dropped (not a full epoch)
    ])
    burden, kept = epoch_burden(mask, epoch_len_samples=100)
    assert len(burden) == 2
    assert np.allclose(burden, [0.0, 1.0])
    assert kept.all()


def test_epoch_burden_empty_input():
    burden, kept = epoch_burden(np.zeros(0, dtype=np.int8), epoch_len_samples=100)
    assert len(burden) == 0 and len(kept) == 0
