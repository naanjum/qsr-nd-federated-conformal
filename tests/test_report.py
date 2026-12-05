import json

from qsrnd.eval.controls import make_validation_clients
from qsrnd.eval.pipeline import ExperimentConfig, run_experiment
from qsrnd.eval.report import result_to_dict, save_sweep_results
from qsrnd.utils.io import load_json


def test_result_to_dict_is_json_serializable():
    clients = make_validation_clients(n_clients=8, n_epochs_per_client=30, seed=0)
    result = run_experiment(clients, ExperimentConfig(n_rounds=5, n_local_epochs=10, seed=0))
    d = result_to_dict(result)
    json.dumps(d)  # must not raise


def test_save_sweep_results_writes_valid_files(tmp_path):
    clients = make_validation_clients(n_clients=8, n_epochs_per_client=30, seed=0)
    results = [
        run_experiment(clients, ExperimentConfig(n_rounds=5, n_local_epochs=10, dropout_rate=dr, seed=0))
        for dr in [0.0, 0.3]
    ]
    json_path = tmp_path / "sweep.json"
    md_path = tmp_path / "sweep.md"
    save_sweep_results(results, str(json_path), str(md_path))

    loaded = load_json(json_path)
    assert len(loaded) == 2

    md_text = md_path.read_text()
    assert "Federated Conformal Coverage Sweep" in md_text
    assert md_text.count("\n|") >= 2  # header separator + at least one data row
