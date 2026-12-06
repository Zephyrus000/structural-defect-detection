"""Train the CNN-Swin crack segmentation model and export centralized MLOps artifacts."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from ..config import ConfigLoader
from ..experiments.reporting import write_results
from ..experiments.runner import ExperimentRunner
from ..utils import file_hash
from .workspace import Workspace, stage_parser


def run(workspace: Workspace) -> None:
    """Train against the workspace manifest and export the chosen checkpoint."""
    logger = workspace.logger("train", "training.log")
    params = workspace.load_params()

    config_path = workspace.root / params["training"]["config"]
    processed_dir = workspace.root / params["data"]["processed_dir"]
    epochs = int(params["training"]["epochs"])
    seed = int(params["training"]["seed"])

    config = ConfigLoader.load(config_path)
    config = replace(
        config,
        data=replace(
            config.data,
            sources=(
                replace(config.data.sources[0], root=str(processed_dir), manifest="manifest.csv"),
            ),
        ),
        training=replace(config.training, epochs=epochs, seed=seed),
        output=replace(config.output, root=str(workspace.artifacts / "runs")),
    )

    run_id = "mlops_latest"
    run_dir = workspace.artifacts / "runs" / run_id
    if run_dir.exists():
        shutil.rmtree(run_dir)

    logger.info("Starting training run (%s, epochs=%d, seed=%d)...", config_path.name, epochs, seed)
    result = ExperimentRunner(config).run(run_id=run_id)
    write_results(run_dir, result, config_path)

    # Export to centralized artifacts/ and reports/
    models_dir = workspace.artifacts / "models"
    metrics_dir = workspace.artifacts / "metrics"
    meta_dir = workspace.artifacts / "metadata"
    reports_dir = workspace.reports
    for d in (models_dir, metrics_dir, meta_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    best_ckpt = run_dir / "checkpoints" / "best.pt"
    central_ckpt = models_dir / "best.pt"
    shutil.copy2(best_ckpt, central_ckpt)

    model_hash = file_hash(central_ckpt)[:12]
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


def main(argv=None, *, default_root: Path | None = None) -> None:
    """Parse command-line settings and execute the train stage."""
    parser = stage_parser(__doc__, default_root)
    args = parser.parse_args(argv)
    run(Workspace(args.root.resolve(), args.params))


if __name__ == "__main__":
    main()
