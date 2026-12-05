#!/usr/bin/env python3
"""
Baseline + deferral-rule comparison, computed from runs (no hardcoded numbers).

Part A: federated conformal vs centralized-linear vs centralized-GBM, scored on
the same test set (coverage, width, AUROC, ECE, Brier, F1), averaged over seeds.
Part B: net-benefit vs fixed-width vs forced deferral on the federated
intervals, at a matched abstention budget (deferral rate, decided-set error,
net benefit).

Usage:
    python scripts/run_comparison.py
    python scripts/run_comparison.py --signal 0.6 --seeds 0 1 2 --tau 0.5
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from qsrnd.eval.baselines import COLLECTORS
from qsrnd.eval.comparison import (
    compare_deferral_rules,
    compare_models,
)
from qsrnd.eval.controls import make_validation_clients
from qsrnd.eval.pipeline import ExperimentConfig
from qsrnd.utils.io import save_json
from qsrnd.utils.logging import get_logger

logger = get_logger("run_comparison")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-clients", type=int, default=25)
    p.add_argument("--n-epochs-per-client", type=int, default=80)
    p.add_argument("--signal", type=float, default=0.6)
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--n-rounds", type=int, default=25)
    p.add_argument("--n-local-epochs", type=int, default=20)
    p.add_argument("--tau", type=float, default=0.5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out-dir", default="outputs/reports")
    args = p.parse_args()

    model_acc: dict[str, dict[str, list]] = {m: defaultdict(list) for m in COLLECTORS}
    deferral_acc: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for seed in args.seeds:
        clients = make_validation_clients(
            n_clients=args.n_clients, n_epochs_per_client=args.n_epochs_per_client,
            signal_strength=args.signal, seed=seed,
        )
        cfg = ExperimentConfig(
            alpha=args.alpha, n_rounds=args.n_rounds, n_local_epochs=args.n_local_epochs, seed=seed,
        )
        for r in compare_models(clients, cfg, tau=args.tau):
            for k in ("coverage", "mean_width", "auroc", "ece", "brier", "f1"):
                model_acc[r.method][k].append(getattr(r, k))
        pred = COLLECTORS["federated"](clients, cfg)
        for r in compare_deferral_rules(pred, tau=args.tau):
            for k in ("deferral_rate", "decided_error_rate", "net_benefit"):
                deferral_acc[r.rule][k].append(getattr(r, k))

    def mean(xs: list) -> float:
        xs = [x for x in xs if not (isinstance(x, float) and np.isnan(x))]
        return float(np.mean(xs)) if xs else float("nan")

    print(f"\n== Model comparison (mean over {len(args.seeds)} seeds, tau={args.tau}) ==")
    print(f"{'method':22s}{'cov':>7s}{'width':>8s}{'AUROC':>7s}{'ECE':>7s}{'Brier':>7s}{'F1':>7s}")
    model_rows = []
    for m in COLLECTORS:
        a = model_acc[m]
        row = {"method": m, **{k: mean(a[k]) for k in ("coverage", "mean_width", "auroc", "ece", "brier", "f1")}}
        model_rows.append(row)
        print(f"{m:22s}{row['coverage']:>7.3f}{row['mean_width']:>8.3f}{row['auroc']:>7.3f}"
              f"{row['ece']:>7.3f}{row['brier']:>7.3f}{row['f1']:>7.3f}")

    print(f"\n== Deferral rules on federated intervals (matched budget, tau={args.tau}) ==")
    print(f"{'rule':14s}{'defer':>8s}{'dec_err':>9s}{'net_benefit':>12s}")
    deferral_rows = []
    for rule in ("net_benefit", "fixed_width", "forced"):
        a = deferral_acc[rule]
        row = {"rule": rule, **{k: mean(a[k]) for k in ("deferral_rate", "decided_error_rate", "net_benefit")}}
        deferral_rows.append(row)
        print(f"{rule:14s}{row['deferral_rate']:>8.3f}{row['decided_error_rate']:>9.4f}{row['net_benefit']:>12.4f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(out_dir / "comparison.json", {
        "args": vars(args), "models": model_rows, "deferral_rules": deferral_rows,
    })

    md = ["# Comparison results\n", f"Mean over seeds {args.seeds}, tau={args.tau}, alpha={args.alpha}.\n",
          "\n## Models\n", "| method | coverage | width | AUROC | ECE | Brier | F1 |",
          "|---|---|---|---|---|---|---|"]
    for r in model_rows:
        md.append(f"| {r['method']} | {r['coverage']:.3f} | {r['mean_width']:.3f} | {r['auroc']:.3f} "
                  f"| {r['ece']:.3f} | {r['brier']:.3f} | {r['f1']:.3f} |")
    md += ["\n## Deferral rules (matched abstention budget)\n",
           "| rule | deferral rate | decided-set error | net benefit |", "|---|---|---|---|"]
    for r in deferral_rows:
        md.append(f"| {r['rule']} | {r['deferral_rate']:.3f} | {r['decided_error_rate']:.4f} "
                  f"| {r['net_benefit']:.4f} |")
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n")
    logger.info("wrote %s and comparison.md", out_dir / "comparison.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
