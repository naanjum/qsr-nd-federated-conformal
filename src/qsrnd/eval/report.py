"""Serialize experiment/sweep results to JSON and a human-readable Markdown
table. Kept separate from pipeline.py so report formatting changes never
touch the statistical logic."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import asdict

import numpy as np

from qsrnd.eval.coverage import simultaneous_coverage_ci
from qsrnd.eval.pipeline import ExperimentResult
from qsrnd.utils.io import save_json


def result_to_dict(r: ExperimentResult) -> dict:
    d = {
        "config": asdict(r.config),
        "qhat": r.qhat,
        "marginal": asdict(r.marginal),
        "worst_client_id": r.worst_client_id,
        "worst_client_coverage": r.worst_client_coverage,
        "n_calib_clients_participated": r.n_calib_clients_participated,
        "n_calib_clients_total": r.n_calib_clients_total,
        "per_client": {cid: asdict(cr) for cid, cr in r.per_client.items()},
    }
    return d


def save_sweep_results(results: list[ExperimentResult], json_path: str, md_path: str) -> None:
    save_json(json_path, [result_to_dict(r) for r in results])

    reports = [(r.marginal.n_covered, r.marginal.n) for r in results]
    sim_cis = simultaneous_coverage_ci(reports)

    lines = [
        "# Federated Conformal Coverage Sweep",
        "",
        ("Bonferroni-corrected simultaneous CIs (`sim_ci_low`, `sim_ci_high`) hold jointly "
         "across every row of this table at the stated confidence level - a single row's CI "
         "excluding the nominal target is a real finding, not a look-and-report artifact."),
        "",
        ("| dropout | comm_cap | alpha | n_test | coverage | nominal | sim_ci_low | sim_ci_high "
         "| mean_width | worst_client_cov |"),
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r, (ci_lo, ci_hi) in zip(results, sim_cis):
        nominal = 1 - r.config.alpha
        lines.append(
            f"| {r.config.dropout_rate:.2f} | {r.config.comm_cap or 'full'} | "
            f"{r.config.alpha:.2f} | {r.marginal.n} | {r.marginal.coverage:.4f} | "
            f"{nominal:.2f} | {ci_lo:.4f} | {ci_hi:.4f} | {r.marginal.mean_width:.4f} | "
            f"{r.worst_client_coverage:.4f} |"
        )
    with open(md_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def pool_by_config(
    results: list[ExperimentResult],
    key_fn: Callable[[ExperimentResult], tuple],
) -> list[dict]:
    """
    Pool several replicate-seed ExperimentResults that share the same system
    setting (e.g. same dropout_rate and comm_cap) into one summary row per
    setting: n_covered/n_total summed across replicates (a valid pooled
    Clopper-Pearson count), mean_width averaged.

    This is a separate, coarser view from `save_sweep_results`, which reports
    every individual replicate row - use this one for a coverage-vs-setting
    curve where the seed replicates are nuisance variation to average over,
    not something to report as separate points.
    """
    groups: dict[tuple, list[ExperimentResult]] = defaultdict(list)
    for r in results:
        groups[key_fn(r)].append(r)

    pooled = []
    for key, group in groups.items():
        n_covered = sum(r.marginal.n_covered for r in group)
        n_total = sum(r.marginal.n for r in group)
        pooled.append({
            "key": key,
            "n_covered": n_covered,
            "n_total": n_total,
            "coverage": n_covered / n_total if n_total > 0 else float("nan"),
            "mean_width": float(np.mean([r.marginal.mean_width for r in group])),
            "n_replicates": len(group),
        })
    return pooled
