#!/usr/bin/env python3
"""
Full dropout-rate x communication-cap sweep: the main experiment this
project exists to run. For each (dropout_rate, comm_cap) cell and each
replicate seed in the config's `sweep` section, trains, calibrates, and
evaluates the federated conformal pipeline, then reports:

  1. every individual replicate row (outputs/reports/sweep.json, sweep.md)
  2. a pooled coverage-vs-dropout-rate curve per comm_cap, with a Bonferroni
     -corrected simultaneous confidence band across the whole grid
     (outputs/reports/sweep_pooled.json)
  3. a figure of that curve (outputs/figures/coverage_vs_dropout.png)

Usage:
    python scripts/run_sweep.py --config configs/quick_smoke.yaml
    python scripts/run_sweep.py --config configs/default.yaml --source synthetic
    python scripts/run_sweep.py --config configs/afdb.yaml --source afdb
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")  # headless: this script may run without a display
import matplotlib.pyplot as plt

from qsrnd.data.factory import build_clients
from qsrnd.eval.coverage import simultaneous_coverage_ci
from qsrnd.eval.pipeline import ExperimentConfig, run_experiment
from qsrnd.eval.report import pool_by_config, save_sweep_results
from qsrnd.utils.config import load_config
from qsrnd.utils.io import save_json
from qsrnd.utils.logging import get_logger

logger = get_logger("run_sweep")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--source", choices=["synthetic", "afdb"], default="synthetic")
    p.add_argument("--out-dir", default="outputs")
    args = p.parse_args()

    cfg = load_config(args.config)
    logger.info("building clients from source=%s", args.source)
    clients = build_clients(args.source, cfg)
    logger.info("loaded %d clients", len(clients))
    if not clients:
        logger.error("no usable clients - check data source / config")
        return 1

    sweep_cfg = cfg["sweep"]
    base_exp_cfg = cfg["experiment"]
    dropout_rates = sweep_cfg["dropout_rates"]
    comm_caps = sweep_cfg["comm_caps"]
    seeds = sweep_cfg["seeds"]

    results = []
    total_cells = len(dropout_rates) * len(comm_caps) * len(seeds)
    done = 0
    for dropout_rate in dropout_rates:
        for comm_cap in comm_caps:
            for seed in seeds:
                overrides = dict(base_exp_cfg)
                overrides.update(dropout_rate=dropout_rate, comm_cap=comm_cap, seed=seed)
                config = ExperimentConfig(**overrides)
                results.append(run_experiment(clients, config))
                done += 1
                logger.info("[%d/%d] dropout=%.2f comm_cap=%s seed=%d -> coverage=%.4f width=%.4f",
                           done, total_cells, dropout_rate, comm_cap, seed,
                           results[-1].marginal.coverage, results[-1].marginal.mean_width)

    out_dir = Path(args.out_dir)
    reports_dir, figures_dir = out_dir / "reports", out_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    save_sweep_results(results, str(reports_dir / "sweep.json"), str(reports_dir / "sweep.md"))

    pooled = pool_by_config(results, key_fn=lambda r: (r.config.dropout_rate, r.config.comm_cap))
    sim_cis = simultaneous_coverage_ci([(row["n_covered"], row["n_total"]) for row in pooled])
    for row, (ci_lo, ci_hi) in zip(pooled, sim_cis):
        row["sim_ci_low"], row["sim_ci_high"] = ci_lo, ci_hi
    save_json(reports_dir / "sweep_pooled.json", pooled)

    _plot_coverage_curve(pooled, nominal=1 - base_exp_cfg["alpha"],
                         out_path=figures_dir / "coverage_vs_dropout.png")

    logger.info("wrote %s, %s, %s, %s", reports_dir / "sweep.json", reports_dir / "sweep.md",
               reports_dir / "sweep_pooled.json", figures_dir / "coverage_vs_dropout.png")
    return 0


def _plot_coverage_curve(pooled: list[dict], nominal: float, out_path: Path) -> None:
    by_cap: dict = {}
    for row in pooled:
        dropout_rate, comm_cap = row["key"]
        by_cap.setdefault(comm_cap, []).append((dropout_rate, row))

    fig, ax = plt.subplots(figsize=(7, 5))
    for comm_cap, rows in sorted(by_cap.items(), key=lambda kv: (kv[0] is not None, kv[0])):
        rows.sort(key=lambda t: t[0])
        xs = [r[0] for r in rows]
        ys = [r[1]["coverage"] for r in rows]
        lo = [r[1]["coverage"] - r[1]["sim_ci_low"] for r in rows]
        hi = [r[1]["sim_ci_high"] - r[1]["coverage"] for r in rows]
        label = "full (uncapped)" if comm_cap is None else f"cap={comm_cap}"
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3, label=label)

    ax.axhline(nominal, color="black", linestyle="--", linewidth=1, label=f"nominal {nominal:.2f}")
    ax.set_xlabel("client dropout rate")
    ax.set_ylabel("marginal coverage (Bonferroni-simultaneous CI)")
    ax.set_title("Federated conformal coverage vs. dropout rate and bandwidth cap")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
