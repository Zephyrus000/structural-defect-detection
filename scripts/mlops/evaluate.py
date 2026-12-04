"""Evaluate the trained crack segmentation model and generate HTML/JSON performance reports."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def setup_logger() -> logging.Logger:
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("mlops_evaluate")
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


def render_performance_html(metrics: dict) -> str:
    m = metrics["metrics"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Performance Report — Structural Defect Detection (Group 2)</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 2rem; color: #1e293b; background: #f8fafc; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.5rem; margin-bottom: 1.5rem; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    h1 {{ margin-top: 0; color: #0f172a; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 1rem; }}
    .kpi {{ background: #f1f5f9; border-radius: 8px; padding: 1rem; }}
    .kpi-label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 1.5rem; font-weight: 700; color: #0f172a; margin-top: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
    th, td {{ text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f8fafc; color: #475569; font-size: 0.85rem; }}
    img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 8px; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>Model Performance Report</h1>
    <p><strong>Project:</strong> Structural Defect Detection (COS40007 — Group 2) &middot;
       <strong>Model Version:</strong> {metrics["model_version"]} &middot;
       <strong>Data Version:</strong> {metrics["data_version"]} &middot;
       <strong>Generated:</strong> {metrics["timestamp"]}</p>
    <div class="grid">
      <div class="kpi"><div class="kpi-label">Validation Dice</div><div class="kpi-val">{m["best_val_dice"]:.4f}</div></div>
      <div class="kpi"><div class="kpi-label">Validation IoU</div><div class="kpi-val">{m["best_val_iou"]:.4f}</div></div>
      <div class="kpi"><div class="kpi-label">Final Train Loss</div><div class="kpi-val">{m["final_train_loss"]:.4f}</div></div>
      <div class="kpi"><div class="kpi-label">Precision / Recall</div><div class="kpi-val">{m["precision"]:.3f} / {m["recall"]:.3f}</div></div>
    </div>
  </div>
  <div class="card">
    <h2>Detailed Evaluation Metrics</h2>
    <table>
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>Checkpoint File</td><td>artifacts/models/best.pt ({metrics["checkpoint_size_kb"]:.1f} KB)</td></tr>
      <tr><td>Epochs Completed</td><td>{metrics["epochs"]}</td></tr>
      <tr><td>Validation Samples</td><td>{m["valid_samples"]}</td></tr>
      <tr><td>Window Betti-0 MAE (Topology)</td><td>{m["window_betti0_mae"] if m["window_betti0_mae"] is not None else "N/A"}</td></tr>
    </table>
  </div>
  <div class="card">
    <h2>Training &amp; Validation Curve</h2>
    <img src="model_results.png" alt="Training loss and validation Dice">
  </div>
</body>
</html>
"""


def main() -> None:
    logger = setup_logger()
    ckpt_path = REPO_ROOT / "artifacts" / "models" / "best.pt"
    history_path = REPO_ROOT / "artifacts" / "metrics" / "training_history.json"
    summary_path = REPO_ROOT / "artifacts" / "metrics" / "validation_summary.json"
    model_ver_path = REPO_ROOT / "artifacts" / "metadata" / "model_version.txt"
    data_ver_path = REPO_ROOT / "artifacts" / "metadata" / "data_version.txt"

    for required in (ckpt_path, history_path, summary_path):
        if not required.exists():
            raise FileNotFoundError(f"Required artifact missing: {required} (run train.py first)")

    # Verify checkpoint integrity
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or not checkpoint:
        raise ValueError(f"Checkpoint {ckpt_path} is empty or malformed")

    history = json.loads(history_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    val = summary["best_validation"]
    overall = val["overall"]

    model_version = (
        model_ver_path.read_text(encoding="utf-8").strip() if model_ver_path.exists() else "unknown"
    )
    data_version = (
        data_ver_path.read_text(encoding="utf-8").split("|")[0].strip()
        if data_ver_path.exists()
        else "unknown"
    )

    eval_metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_type": "CNN-Swin Hybrid Segmentation (Persistent Homology)",
        "model_version": model_version,
        "data_version": data_version,
        "config": summary["config"],
        "epochs": len(history),
        "checkpoint_size_kb": round(ckpt_path.stat().st_size / 1024.0, 2),
        "metrics": {
            "final_train_loss": float(history[-1]["training"]["total"]),
            "best_val_dice": float(
                val["selection"].get("macro_dice", val["selection"].get("crack_dice"))
            ),
            "best_val_iou": float(overall["iou"]),
            "precision": float(overall.get("precision") or 0.0),
            "recall": float(overall.get("recall") or 0.0),
            "window_betti0_mae": overall.get("window_betti0_mae"),
            "valid_samples": int(overall["valid_samples"]),
        },
    }

    metrics_dir = REPO_ROOT / "artifacts" / "metrics"
    reports_dir = REPO_ROOT / "reports"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    eval_path = metrics_dir / "evaluation_metrics.json"
    eval_path.write_text(json.dumps(eval_metrics, indent=2), encoding="utf-8")

    baseline_path = metrics_dir / "baseline_metrics.json"
    if not baseline_path.exists():
        baseline_path.write_text(json.dumps(eval_metrics, indent=2), encoding="utf-8")

    (reports_dir / "performance_report.html").write_text(
        render_performance_html(eval_metrics), encoding="utf-8"
    )
    logger.info(
        "Evaluation complete: Dice=%.4f, IoU=%.4f, saved to %s",
        eval_metrics["metrics"]["best_val_dice"],
        eval_metrics["metrics"]["best_val_iou"],
        eval_path,
    )


if __name__ == "__main__":
    main()
