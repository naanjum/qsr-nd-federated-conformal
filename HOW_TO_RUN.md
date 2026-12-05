# How to run this project

Every command below is copy-pasteable from the repository root
(`~/Documents/QSR_ND_Federated_Conformal/`). Commands are written for macOS
(zsh/bash) and are grouped in the order you'd actually use them:
install, verify, smoke-test, run for real, run on real AFDB data, develop.

## 0. Requirements

- Python >= 3.10. macOS ships `/usr/bin/python3` as 3.9, which is too old, so
  install a newer one once: `brew install python@3.11` (or from python.org).
  Check with `python3.11 --version`.
- No GPU needed. No `torch` dependency - the regression model is linear by
  design (see `docs/DECISIONS.md` #5), so this runs fine on a laptop CPU.

## 1. Install

```bash
cd ~/Documents/QSR_ND_Federated_Conformal

# Create and activate a virtualenv (once per project; activate it in every new terminal)
python3.11 -m venv .venv
source .venv/bin/activate

# Option A (recommended): editable install via pyproject.toml
pip install -e ".[dev]"          # core + pytest/ruff
pip install -e ".[dev,afdb]"     # also pulls in wfdb, needed for real AFDB data

# Option B: plain requirements.txt
pip install -r requirements.txt
```

Inside the activated virtualenv, `python` and `pip` point to the right
interpreter. Without activating it, use `python3` / `pip3` instead, since
macOS has no plain `python` or `pip` command.

## 2. Verify the install

```bash
python -c "import qsrnd; print('qsrnd import OK')"
```

## 3. Run the test suite

```bash
python -m pytest tests/ -q                              # ~100+ tests, a few seconds
python -m pytest tests/ -q --cov=qsrnd --cov-report=term-missing   # with coverage report
```

Expected: all tests pass. Coverage is ~98% line coverage at the time of
writing; the remaining lines are network-dependent AFDB download paths that
cannot be exercised offline (see `docs/ARCHITECTURE.md`).

Optional lint check (the codebase is ruff-clean under this config):

```bash
python -m ruff check src/ scripts/
```

## 4. Known-answer validation (run this before trusting anything else)

This is the automated version of the project's core discipline: before any
result is trusted, the pipeline must recover the correct answer on
synthetic data where the ground truth is known by construction. Concretely,
it checks that empirical coverage sits at the nominal `1 - alpha` target
across a grid of regressor-quality settings (a conformal-prediction
guarantee should hold even when the underlying model is bad - only the
interval width should change, never the coverage).

```bash
python scripts/run_validation.py
```

Exit code `0` and a final `VALIDATION: PASS` line means the instrument is
trustworthy. A `FAIL` means something is broken upstream of any AFDB result
- do not proceed until it passes. Useful flags:

```bash
python scripts/run_validation.py --n-clients 40 --seeds 0 1 2 3 4   # more replicates, slower
python scripts/run_validation.py --n-rounds 15 --n-local-epochs 15  # faster, coarser check
```

Output: `outputs/reports/validation.json`.

## 5. Smoke-test the full pipeline (seconds, not minutes)

```bash
python scripts/run_experiment.py --config configs/quick_smoke.yaml
```

Runs one federated-train -> federated-conformal-calibrate -> evaluate pass
on a tiny synthetic cohort and prints q-hat, marginal coverage, mean
interval width, and worst-client coverage. Output:
`outputs/reports/experiment.json`.

Override any system-constraint setting from the command line without
touching the config file:

```bash
python scripts/run_experiment.py --config configs/quick_smoke.yaml \
    --dropout-rate 0.3 --comm-cap 5 --seed 1
```

## 6. Run a single experiment for real (synthetic data, full-size)

```bash
python scripts/run_experiment.py --config configs/default.yaml
```

`configs/default.yaml` uses 25 synthetic clients x 80 epochs each, 30 FedAvg
rounds - takes roughly a minute on a single CPU core. Edit the `data:` and
`experiment:` blocks in that file to change cohort size, rounds, alpha, etc.

## 7. Run the full dropout x bandwidth-cap sweep (the main experiment)

This is what the project exists to produce: a coverage-vs-dropout-rate
curve at several bandwidth caps, with a Bonferroni-corrected simultaneous
confidence band across the whole grid (see `docs/DECISIONS.md` #4 for why
that correction is not optional).

```bash
python scripts/run_sweep.py --config configs/quick_smoke.yaml   # fast, ~seconds
python scripts/run_sweep.py --config configs/default.yaml       # full grid, several minutes
```

Outputs (all under `outputs/`):

- `reports/sweep.json`, `reports/sweep.md` - every individual replicate row
- `reports/sweep_pooled.json` - coverage pooled across seed replicates per
  (dropout_rate, comm_cap) cell, with simultaneous CIs
- `figures/coverage_vs_dropout.png` - the coverage-vs-dropout curve, one
  line per bandwidth cap, with error bars from the simultaneous CI

The grid itself is set in the config's `sweep:` block:

```yaml
sweep:
  dropout_rates: [0.0, 0.1, 0.2, 0.3, 0.5]
  comm_caps: [null, 50, 20, 5, 1]   # null = uncapped/full calibration report
  seeds: [0, 1, 2]
```

## 8. Running on real MIT-BIH AFDB data

The AFDB loader (`qsrnd.data.afdb_loader`) is implemented and unit-tested
(`tests/test_afdb_loader_synthetic_wfdb.py` round-trips a synthetic wfdb
record this codebase writes itself, so the loader logic is verified without
needing network access). To run on the **real** 23-subject cohort you need
either pre-downloaded records or network access to PhysioNet:

```bash
pip install -e ".[afdb]"     # installs wfdb, if not already installed

# Option A: let wfdb download the records (needs network access to physionet.org)
#   edit configs/afdb.yaml: set afdb.download: true
python scripts/run_experiment.py --config configs/afdb.yaml --source afdb

# Option B: pre-download separately, then point data_dir at it
python -c "import wfdb; wfdb.dl_database('afdb', './data/afdb')"
python scripts/run_experiment.py --config configs/afdb.yaml --source afdb
python scripts/run_sweep.py --config configs/afdb.yaml --source afdb
```

If this sandbox/environment has no route to PhysioNet, run this step on a
machine that does (a laptop, a university network) - nothing else in the
pipeline needs network access.

AFDB-specific settings live in `configs/afdb.yaml`'s `afdb:` block (epoch
length, RR feature sub-windowing, purity thresholds, train/calib/test
fractions). `min_test_epochs` in the `experiment:` block is set lower (3)
than the synthetic default (5) because real AFDB records yield far fewer
usable epochs per subject than the synthetic generator does.

## 8b. MIMIC-IV real-outcome association arm

This arm validates that the AF target the model estimates is genuinely
*associated* with real downstream outcomes (ischaemic stroke, mortality) in a
large clinical cohort. It is an ASSOCIATION analysis, not prediction of a timed
event (ICD codes are encounter-level billing diagnoses, not index-timed), and
MIMIC-IV-ECG is 10 s 12-lead ECG, so it validates AF *detection* granularity,
not AF *burden*. See `docs/DECISIONS.md` #7-8 and the project design doc.

Requires (done once, by you - not reachable from a sandbox):

1. On physionet.org: complete the CITI "Data or Specimens Only Research"
   course, add institutional affiliation, and sign the MIMIC-IV Data Use
   Agreement (~1-2 weeks to approve). MIMIC-IV-ECG v1.0 is already open access;
   only the clinical outcome tables are credentialed.
2. Download locally (the clinical tables prompt for your PhysioNet login).
   macOS does not include `wget`; install it once with `brew install wget`.

```bash
# clinical tables (hosp module has diagnoses_icd / admissions / patients)
wget -r -N -c -np --user <your_physionet_user> --ask-password \
    https://physionet.org/files/mimiciv/3.1/
# ECG waveforms (open access, no login)
wget -r -N -c -np https://physionet.org/files/mimic-iv-ecg/1.0/
```

The cohort + AF/stroke/mortality label extraction
(`qsrnd.data.mimic_cohort`) is implemented and unit-tested on synthetic tables
(`tests/test_mimic_cohort.py`) so the ICD logic is verified without the real
data. Use `primary_only=True` for the headline analysis (principal-diagnosis
ICD codes are far more reliable than secondary ones). Never pass a PhysioNet
password to this project or any script - the download is the only step that
needs it, and `wget --ask-password` prompts for it interactively.

## 9. Common troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `ModuleNotFoundError: qsrnd` | Run `pip install -e .` from the repo root, or run scripts from the repo root (they insert `src/` onto `sys.path` themselves as a fallback). |
| `ModuleNotFoundError: wfdb` | Only needed for `--source afdb`. `pip install -e ".[afdb]"`. |
| `run_validation.py` reports `FAIL` | Do not proceed to real data. Re-run with more seeds/rounds first (`--seeds 0 1 2 3 4 5`) to rule out a one-off unlucky draw; a reproducible FAIL is a real bug - see `docs/DECISIONS.md` for the two prior bugs this exact check caught. |
| AFDB load returns 0 clients | Check `afdb.data_dir` in the config actually contains the `.hea`/`.dat`/`.atr`/`.qrs` files, or set `afdb.download: true` with network access. |
| A script hangs / is slow | `configs/default.yaml` and `configs/afdb.yaml` run real-size grids (minutes). Use `configs/quick_smoke.yaml` while iterating. |

## 10. Development loop

```bash
python -m ruff check --fix src/ scripts/ tests/     # auto-fix style issues
python -m pytest tests/ -q --cov=qsrnd --cov-report=term-missing
python scripts/run_validation.py                      # re-validate after any change
                                                        # to fl/, conformal/, or eval/
```

Any change to `qsrnd.fl`, `qsrnd.conformal`, or `qsrnd.eval` should be
followed by re-running `scripts/run_validation.py` before trusting a new
AFDB or sweep result - that script is the project's own regression test
against the two false-positive bugs documented in `docs/DECISIONS.md`.
