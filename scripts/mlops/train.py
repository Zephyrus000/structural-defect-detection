"""Train the CNN-Swin crack segmentation model and export centralized MLOps artifacts."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from model import write_results  # noqa: E402
from structural_defect_detection.config import ConfigLoader, SourceConfig  # noqa: E402
from structural_defect_detection.experiments.runner import ExperimentRunner  # noqa: E402

PARAMS_PATH = REPO_ROOT / "params.yaml"


def setup_logger() -> logging.Logger:
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mlops_train")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
        fh = logging.FileHandler(log_dir / "training.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def main() -> None:
    logger = setup_logger()
    with PARAMS_PATH.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)

    config_path = REPO_ROOT / params["training"]["config"]
    processed_dir = REPO_ROOT / params["data"]["processed_dir"]
    epochs = int(params["training"]["epochs"])
    seed = int(params["training"]["seed"])

    config = ConfigLoader.load(config_path)
    config = replace(
        config,
        data=replace(
            config.data,
            sources=(
                SourceConfig(
                    name="cif-dataset",
                    root=str(processed_dir),
                    manifest="manifest.csv",
                ),
            ),
        ),
        training=replace(config.training, epochs=epochs, seed=seed),
        output=replace(config.output, root=str(REPO_ROOT / "artifacts" / "runs")),
    )

    run_id = "mlops_latest"
    run_dir = REPO_ROOT / "artifacts" / "runs" / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)

    logger.info("Starting training run (%s, epochs=%d, seed=%d)...", config_path.name, epochs, seed)
    result = ExperimentRunner(config).run(run_id=run_id)
    write_results(run_dir, result, config_path)

    # Export to centralized artifacts/ and reports/
    models_dir = REPO_ROOT / "artifacts" / "models"
    metrics_dir = REPO_ROOT / "artifacts" / "metrics"
    meta_dir = REPO_ROOT / "artifacts" / "metadata"
    reports_dir = REPO_ROOT / "reports"
    for d in (models_dir, metrics_dir, meta_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_ckpt = run_dir / "checkpoints" / "best.pt"
    central_ckpt = models_dir / "best.pt"
    shutil.copy2(best_ckpt, central_ckpt)

    model_hash = hashlib.sha256(central_ckpt.read_bytes()).hexdigest()[:12]
    now_iso = datetime.now(timezone.utc).isoformat()

    (metrics_dir / "training_history.json").write_text(
        json.dumps(result["history"], indent=2), encoding="utf-8"
    )
    (metrics_dir / "validation_summary.json").write_text(
        json.dumps(
            {
                "timestamp": now_iso,
                "config": config_path.name,
                "seed": result["seed"],
                "epochs": len(result["history"]),
                "optimizer_steps": result["optimizer_steps"],
                "best_validation": result["best_validation"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (meta_dir / "model_version.txt").write_text(f"v-{model_hash}\n", encoding="utf-8")
    (meta_dir / "last_retrain.txt").write_text(f"{now_iso}\n", encoding="utf-8")
    shutil.copy2(run_dir / "model_results.png", reports_dir / "model_results.png")

    selection = result["best_validation"]["selection"]
    logger.info(
        "Training complete: model=v-%s, best_val_dice=%.4f, best_val_iou=%.4f",
        model_hash,
        selection.get("macro_dice", selection.get("crack_dice")),
        result["best_validation"]["overall"]["iou"],
    )


if __name__ == "__main__":
    main()
