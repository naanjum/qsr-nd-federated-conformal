#!/usr/bin/env python3
"""
Run a single federated conformal AF-burden experiment from a config file.

Usage:
    python scripts/run_experiment.py --config configs/quick_smoke.yaml
    python scripts/run_experiment.py --config configs/default.yaml --source synthetic \
        --dropout-rate 0.3 --comm-cap 5
    python scripts/run_experiment.py --config configs/afdb.yaml --source afdb
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from qsrnd.data.factory import build_clients
from qsrnd.eval.pipeline import run_experiment
from qsrnd.eval.report import result_to_dict
from qsrnd.utils.config import experiment_config_from_dict, load_config
from qsrnd.utils.io import save_json
from qsrnd.utils.logging import get_logger

logger = get_logger("run_experiment")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--source", choices=["synthetic", "afdb"], default="synthetic")
    p.add_argument("--dropout-rate", type=float, default=None)
    p.add_argument("--calib-dropout-rate", type=float, default=None)
    p.add_argument("--comm-cap", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="outputs/reports/experiment.json")
    args = p.parse_args()

    cfg = load_config(args.config)
    overrides = {}
    for flag, key in [("dropout_rate", "dropout_rate"), ("calib_dropout_rate", "calib_dropout_rate"),
                      ("comm_cap", "comm_cap"), ("seed", "seed")]:
        val = getattr(args, flag)
        if val is not None:
            overrides[key] = val

    logger.info("building clients from source=%s", args.source)
    clients = build_clients(args.source, cfg)
    logger.info("loaded %d clients", len(clients))
    if not clients:
        logger.error("no usable clients - check data source / config")
        return 1

    exp_config = experiment_config_from_dict(cfg["experiment"], **overrides)
    logger.info("running experiment: %s", exp_config)
    result = run_experiment(clients, exp_config)

    print(f"\nq-hat: {result.qhat:.4f}")
    print(f"marginal coverage: {result.marginal.coverage:.4f} "
          f"(nominal {1 - exp_config.alpha:.2f}, n={result.marginal.n})")
    print(f"mean interval width: {result.marginal.mean_width:.4f}")
    print(f"worst-client coverage: {result.worst_client_coverage:.4f} "
          f"(client {result.worst_client_id})")
    print(f"calibration participants: {result.n_calib_clients_participated}/"
          f"{result.n_calib_clients_total}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_json(out_path, result_to_dict(result))
    logger.info("wrote %s", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
