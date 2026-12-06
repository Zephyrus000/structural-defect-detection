"""Verify that the reusable MLOps stages share an explicit workspace."""

import json
import shutil
from pathlib import Path

import yaml

from structural_defect_detection.mlops import evaluate, monitor, preprocess_new_data, train


def test_run_all_stages_in_selected_workspace(tmp_path, real_config):
    workspace = tmp_path / "mlops"
    workspace.mkdir()
    shutil.copytree(Path(real_config.data.sources[0].root), workspace / "processed")
    config = workspace / "experiment.yaml"
    config.write_text(yaml.safe_dump(real_config.to_dict()), encoding="utf-8")
    params = workspace / "pipeline.yaml"
    defaults = Path(__file__).resolve().parents[1] / "params.yaml"
    settings = yaml.safe_load(defaults.read_text(encoding="utf-8"))
    settings["data"].update(processed_dir="processed", incoming_dir="incoming")
    settings["training"].update(config=config.name, epochs=1)
    params.write_text(yaml.safe_dump(settings), encoding="utf-8")

    args = ["--root", str(workspace), "--params", params.name]
    for stage in (preprocess_new_data, train, evaluate, monitor):
        stage.main(args)

    artifacts = workspace / "artifacts"
    metrics = json.loads((artifacts / "metrics/evaluation_metrics.json").read_text(encoding="utf-8"))
    assert metrics["config"] == config.name
    assert metrics["model_type"] == real_config.model.name
    assert metrics["epochs"] == 1
    assert metrics["metrics"]["valid_samples"] == 1
    assert (artifacts / "models/best.pt").is_file()
    assert (workspace / "reports/model_results.png").is_file()
    assert (workspace / "retrain_needed.txt").read_text(encoding="utf-8").strip() == "false"
