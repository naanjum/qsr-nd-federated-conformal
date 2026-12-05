from qsrnd.eval.controls import make_validation_clients
from qsrnd.eval.pipeline import ExperimentConfig, run_experiment
from qsrnd.eval.report import pool_by_config


def test_pool_by_config_sums_counts_across_seed_replicates():
    clients_by_seed = {
        s: make_validation_clients(n_clients=8, n_epochs_per_client=30, seed=s) for s in [0, 1]
    }
    results = []
    for dr in [0.0, 0.3]:
        for s in [0, 1]:
            config = ExperimentConfig(n_rounds=5, n_local_epochs=10, dropout_rate=dr, seed=s)
            results.append(run_experiment(clients_by_seed[s], config))

    pooled = pool_by_config(results, key_fn=lambda r: (r.config.dropout_rate, r.config.comm_cap))
    assert len(pooled) == 2  # one row per distinct dropout_rate (comm_cap constant here)
    for row in pooled:
        assert row["n_replicates"] == 2
        matching = [r for r in results if r.config.dropout_rate == row["key"][0]]
        assert row["n_total"] == sum(r.marginal.n for r in matching)
        assert row["n_covered"] == sum(r.marginal.n_covered for r in matching)
