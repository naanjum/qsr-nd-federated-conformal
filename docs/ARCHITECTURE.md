# Architecture

## Data flow

```
raw data (synthetic generator | AFDB wfdb records)
        |
        v
qsrnd.data.client.Client   (per-subject: features, true_burden,
                              contiguous train/calib/test epoch indices)
        |
        v
qsrnd.fl.server.run_federated_training
        |  - fits ONE federated feature standardizer (qsrnd.models.standardizer)
        |  - FedAvg rounds over qsrnd.models.quantile_model.QuantileLinearModel,
        |    with qsrnd.fl.dropout per-round client participation masks
        v
global QuantileWeights + Standardizer
        |
        v
qsrnd.conformal.cqr
        |  - each client reports (possibly qsrnd.fl.communication-compressed)
        |    local conformity scores on its CALIB split
        |  - server pools reports -> one global q-hat
        v
qsrnd.eval.pipeline.run_experiment -> ExperimentResult
        |  - conformal_predict on each client's TEST split
        |  - qsrnd.eval.coverage: marginal + per-client + worst-client coverage,
        |    Clopper-Pearson / Bonferroni-simultaneous CIs
        v
qsrnd.eval.report -> JSON + Markdown + (scripts/run_sweep.py) a figure
```

## Package layout (`src/qsrnd/`)

- **`data/`** - everything about turning raw signal into a `Client`.
  - `rhythm.py` - dense rhythm mask + epoch burden from `.atr`-style
    annotations. Labels ONLY. No feature computation here (see
    `docs/DECISIONS.md` #6).
  - `rr_features.py` - RR-interval summary statistics from beat timestamps.
    Features ONLY, never reads rhythm labels.
  - `synthetic.py` - multi-client synthetic burden generator with KNOWN
    ground truth, used by the validation harness.
  - `afdb_loader.py` - wfdb I/O wiring rhythm.py + rr_features.py into
    `Client` objects for MIT-BIH AFDB.
  - `splits.py` - contiguous (time-ordered) train/calib/test block split
    within one client, to avoid leaking temporally-autocorrelated epochs
    across splits.
  - `client.py` - the `Client` dataclass and the array->Client builder used
    by both synthetic and (indirectly) real data.
  - `factory.py` - single `build_clients(source, config)` entry point so
    scripts never import a specific data source directly.

- **`models/`** - the regression model and its federated-averaging-friendly
  parameterization.
  - `quantile_model.py` - linear pinball-loss quantile regression (two
    independently-trained quantile heads), trained by gradient descent so
    FedAvg's weight averaging is well-defined (see `docs/DECISIONS.md` #5).
  - `standardizer.py` - federated feature standardization: clients report
    only (sum, sum-of-squares, count), never raw data.

- **`fl/`** - the federated-learning system layer.
  - `dropout.py` - deterministic per-round client participation masks.
  - `communication.py` - bandwidth-capped calibration reporting (a
    fixed-size quantile-marker sketch) and the weighted-quantile primitive
    that both compressed and uncompressed reports are consumed through.
  - `client_state.py` - one client's local training step.
  - `server.py` - the FedAvg round loop tying dropout + local training +
    weight averaging together.

- **`conformal/`** - the trustworthy-AI layer.
  - `cqr.py` - conformalized quantile regression: conformity scores, the
    finite-sample split-conformal quantile-level correction, per-client
    calibration reporting (dropout- and bandwidth-cap-aware), global q-hat
    aggregation, and the final clipped prediction interval.

- **`eval/`** - measurement, never mutates model state.
  - `coverage.py` - marginal/per-client/worst-client coverage,
    Clopper-Pearson exact CIs, Bonferroni-simultaneous CIs across a sweep.
  - `controls.py` - known-answer synthetic client builder for the
    validation harness.
  - `pipeline.py` - `ExperimentConfig` / `run_experiment`: wires training +
    calibration + evaluation into one call under one system-constraint
    setting.
  - `report.py` - JSON/Markdown serialization and seed-pooling for a sweep.

- **`utils/`** - determinism, validation assertions, config loading, I/O,
  logging. No statistical or domain logic lives here.

## Why this layout

Every statistical claim (coverage, the FedAvg average, the standardizer)
lives in exactly one file with exactly one responsibility, and `eval/` never
imports anything that could let evaluation code accidentally influence
training. This is what makes it possible to unit-test the FL server without
touching conformal prediction, and to unit-test conformal prediction without
touching the FL server - which is how the test suite reaches ~98% line
coverage without a single end-to-end-only test file.

## Reproducibility

Every stochastic operation derives its randomness from
`qsrnd.utils.seeding.make_rng` / `child_seed`, never from
`numpy.random.seed`'s global state. `child_seed(base_seed, *tags)` hashes
the full tag tuple (component name, client id, round index, ...) so that,
for example, client 3's round-7 dropout draw and client 7's round-3 draw
cannot accidentally collide the way naive `base_seed + round_idx` arithmetic
would. Given the same seed, every experiment in this repository is bit-exact
reproducible - enforced by `test_*_deterministic_given_seed` tests in every
layer that touches randomness.
