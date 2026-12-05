"""
MIT-BIH AFDB loader: turns raw wfdb records into per-client (per-subject)
epoch-level (features, true_burden) arrays via qsrnd.data.rhythm (labels)
and qsrnd.data.rr_features (features).

Requires network access to PhysioNet for `download=True`, or pre-downloaded
records under `data_dir`. Not exercised by the test suite for that reason;
tests/test_afdb_loader_synthetic_wfdb.py instead round-trips wfdb records
this codebase writes itself, which exercises the exact same code path
(wfdb.rdsamp / wfdb.rdann -> dense mask -> RR features) without needing
network access.
"""
from __future__ import annotations

import numpy as np

from qsrnd.data.client import Client
from qsrnd.data.rhythm import (
    AF_RHYTHMS,
    NON_AF_RHYTHMS,
    dense_rhythm_mask,
    epoch_burden,
)
from qsrnd.data.rr_features import (
    epoch_rr_features,
    rr_series_from_beats,
)
from qsrnd.data.splits import contiguous_block_split
from qsrnd.utils.logging import get_logger

logger = get_logger(__name__)

# 23 AFDB records shipping both ECG channels; 00735 and 03665 have
# annotations only (no waveform) and are excluded by design, not by error.
AFDB_RECORDS = [
    "04015", "04043", "04048", "04126", "04746", "04908", "04936", "05091",
    "05121", "05261", "06426", "06453", "06995", "07162", "07859", "07879",
    "07910", "08215", "08219", "08378", "08405", "08434", "08455",
]


def load_afdb_record(
    record_path: str,
    *,
    fs: float,
    epoch_s: float = 1800.0,
    min_labelled_fraction: float = 0.5,
    n_subwindows: int = 5,
    min_beats_per_subwindow: int = 3,
    train_frac: float = 0.6,
    calib_frac: float = 0.2,
    min_per_split: int = 3,
    rhythm_ann_ext: str = "atr",
    beat_ann_ext: str = "qrs",
) -> Client | None:
    """
    Load one wfdb record into a Client. Returns None if too few epochs pass
    both the label-purity gate and the feature-sufficiency gate to build a
    usable train/calib/test split - a record that can't support the split is
    dropped explicitly here rather than crashing deep in a downstream
    aggregation step.
    """
    import wfdb

    sig, _meta = wfdb.rdsamp(record_path)
    n_samples = sig.shape[0]
    rhythm_ann = wfdb.rdann(record_path, rhythm_ann_ext)
    beat_ann = wfdb.rdann(record_path, beat_ann_ext)

    mask = dense_rhythm_mask(
        rhythm_ann.sample, [str(a).strip() for a in rhythm_ann.aux_note], n_samples,
        af_rhythms=AF_RHYTHMS, non_af_rhythms=NON_AF_RHYTHMS,
    )
    epoch_len = round(epoch_s * fs)
    burden, kept_labels = epoch_burden(mask, epoch_len, min_labelled_fraction=min_labelled_fraction)

    rr, rr_end = rr_series_from_beats(beat_ann.sample, fs)

    n_epochs = len(burden)
    feats, keep_idx = [], []
    for e in range(n_epochs):
        if not kept_labels[e]:
            continue
        f = epoch_rr_features(
            rr, rr_end, e * epoch_len, (e + 1) * epoch_len,
            n_subwindows=n_subwindows, min_beats_per_subwindow=min_beats_per_subwindow,
        )
        if f is None:
            continue
        feats.append(f)
        keep_idx.append(e)

    if len(feats) < min_per_split * 3:
        logger.warning("record %s: only %d usable epochs, dropping", record_path, len(feats))
        return None

    features = np.stack(feats)
    true_burden = burden[np.asarray(keep_idx)]

    try:
        split = contiguous_block_split(
            len(true_burden), train_frac=train_frac, calib_frac=calib_frac,
            min_per_split=min_per_split,
        )
    except ValueError as e:
        logger.warning("record %s: %s, dropping", record_path, e)
        return None

    cid = record_path.rsplit("/", 1)[-1]
    return Client(cid, features, true_burden, split.train, split.calib, split.test)


def load_afdb_clients(
    data_dir: str,
    *,
    fs: float = 250.0,
    records: list[str] | None = None,
    download: bool = False,
    **kwargs,
) -> list[Client]:
    import wfdb

    records = records if records is not None else AFDB_RECORDS
    clients = []
    for rec in records:
        try:
            if download:
                wfdb.dl_database("afdb", data_dir, records=[rec])
            client = load_afdb_record(f"{data_dir}/{rec}", fs=fs, **kwargs)
        except Exception as e:  # noqa: BLE001 - one bad record must not abort the run
            logger.warning("record %s: load failed (%s), skipping", rec, e)
            continue
        if client is not None:
            clients.append(client)
    return clients
