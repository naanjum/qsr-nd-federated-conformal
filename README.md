# QSR-ND: Federated Conformal AF-Burden Estimation

A communication- and dropout-aware federated learning pipeline that
estimates **atrial fibrillation (AF) burden** - the fraction of time a
person spends in AF, the clinically established stroke-risk marker - from
ECG/PPG-derived features, with **distribution-free coverage guarantees**
(conformalized quantile regression) that are stress-tested under realistic
wearable-deployment constraints: client dropout and bandwidth-capped
calibration reporting.

This is **not** a stroke-prediction model, and does not claim to detect
stroke hours before onset. See `docs/DECISIONS.md` for why that framing was
abandoned and what replaced it.

**Falsifiable claim under test:** a federated conformal AF-burden estimator
retains its nominal marginal-coverage guarantee under client dropout and
bandwidth-capped calibration exchange, without requiring every client to be
always-connected or to send full-precision calibration data.

## Quickstart

```bash
pip install -e .[dev]
python -m pytest tests/ -q                          # 100+ tests, ~5s
python scripts/run_validation.py                     # known-answer sanity check
python scripts/run_sweep.py --config configs/quick_smoke.yaml
```

See **`HOW_TO_RUN.md`** for the full command reference (installation,
tests, every script, every config, real-AFDB setup, troubleshooting).

## Layout

```
src/qsrnd/       the package: data, models, fl, conformal, eval, utils
scripts/         thin CLIs over the package (run_validation, run_experiment, run_sweep)
configs/         YAML experiment configs (quick_smoke, default, afdb)
tests/           pytest suite, ~98% line coverage
docs/            ARCHITECTURE.md (how it fits together), DECISIONS.md (why)
outputs/         generated reports/figures land here (gitignored, dirs kept)
```

## Status

- Federated training, dropout, bandwidth-capped conformal calibration, and
  coverage evaluation are implemented, tested, and validated against
  known-ground-truth synthetic controls (`scripts/run_validation.py`).
- The MIT-BIH AFDB loader (`qsrnd.data.afdb_loader`) is implemented and
  unit-tested against a self-written synthetic wfdb record (no network
  needed for that test); running it against the real 23-subject AFDB
  cohort requires either pre-downloaded records or network access to
  PhysioNet - see `HOW_TO_RUN.md`.
