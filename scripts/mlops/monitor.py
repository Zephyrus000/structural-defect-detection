"""Monitor data quality, input distribution drift, and model performance degradation."""

from __future__ import annotations

import csv
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

try:
    from scipy.stats import ks_2samp
except ImportError:
    ks_2samp = None

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = REPO_ROOT / "params.yaml"


def setup_loggers() -> tuple[logging.Logger, logging.Logger]:
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    mon_logger = logging.getLogger("monitoring")
    mon_logger.setLevel(logging.INFO)
    if not mon_logger.handlers:
        fh = logging.FileHandler(log_dir / "monitoring.log", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        mon_logger.addHandler(fh)
        mon_logger.addHandler(sh)

    drift_logger = logging.getLogger("drift_detection")
    drift_logger.setLevel(logging.INFO)
    if not drift_logger.handlers:
        dfh = logging.FileHandler(log_dir / "drift_detection.log", encoding="utf-8")
        dfh.setFormatter(fmt)
        drift_logger.addHandler(dfh)

    return mon_logger, drift_logger


def check_data_quality(processed_dir: Path) -> dict:
    manifest_path = processed_dir / "manifest.csv"
    issues: list[str] = []
    checked = 0
    if not manifest_path.exists():
        return {"status": "FAIL", "checked_samples": 0, "issues": ["manifest.csv not found"]}

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        checked += 1
        sid = row.get("sample_id", f"row-{checked}")
        img_path = processed_dir / row["image"]
        msk_path = processed_dir / row["mask"]
        if not img_path.exists() or not msk_path.exists():
            issues.append(f"{sid}: missing image or mask file")
            continue
        try:
            with Image.open(img_path) as img, Image.open(msk_path) as msk:
                if img.size != msk.size:
                    issues.append(f"{sid}: image/mask size mismatch {img.size} vs {msk.size}")
                arr = np.asarray(img, dtype=np.float32)
                if not np.isfinite(arr).all():
                    issues.append(f"{sid}: non-finite pixel values")
                m_arr = np.asarray(msk)
                invalid_vals = set(np.unique(m_arr).tolist()) - {0, 128, 255}
                if invalid_vals:
                    issues.append(f"{sid}: unexpected mask values {sorted(invalid_vals)}")
        except Exception as exc:
            issues.append(f"{sid}: failed to decode ({exc})")

    return {
        "status": "PASS" if not issues else "WARN",
        "checked_samples": checked,
        "issues": issues,
    }


def detect_data_drift(ref_samples: list[dict], cur_samples: list[dict], thresholds: dict) -> dict:
    features = [
        ("brightness_mean", thresholds["brightness_shift_threshold"]),
        ("contrast_std", thresholds["contrast_shift_threshold"]),
        ("blur_laplacian", thresholds["blur_shift_threshold"]),
        ("crack_pixel_ratio", thresholds["crack_ratio_shift_threshold"]),
    ]
    ks_alpha = float(thresholds.get("ks_pvalue_threshold", 0.05))
    results = {}
    any_drift = False

    for feat, rel_thresh in features:
        ref_vals = np.array([float(s[feat]) for s in ref_samples], dtype=np.float64)
        cur_vals = np.array([float(s[feat]) for s in cur_samples], dtype=np.float64)
        ref_mean = float(ref_vals.mean()) if len(ref_vals) else 0.0
        cur_mean = float(cur_vals.mean()) if len(cur_vals) else 0.0
        denom = abs(ref_mean) if abs(ref_mean) > 1e-8 else 1.0
        rel_shift = abs(cur_mean - ref_mean) / denom

        p_value = None
        ks_stat = None
        if ks_2samp is not None and len(ref_vals) >= 2 and len(cur_vals) >= 2:
            stat = ks_2samp(ref_vals, cur_vals)
            ks_stat = float(stat.statistic)
            p_value = float(stat.pvalue)

        drifted = bool(rel_shift > rel_thresh or (p_value is not None and p_value < ks_alpha))
        if drifted:
            any_drift = True

        results[feat] = {
            "reference_mean": round(ref_mean, 6),
            "current_mean": round(cur_mean, 6),
            "relative_shift": round(rel_shift, 4),
            "threshold": rel_thresh,
            "ks_statistic": round(ks_stat, 4) if ks_stat is not None else None,
            "ks_pvalue": round(p_value, 4) if p_value is not None else None,
            "drift_detected": drifted,
        }

    return {"drift_detected": any_drift, "features": results}


def render_dashboard_html(report: dict) -> str:
    status_color = "#dc2626" if report["retrain_needed"] else "#16a34a"
    status_text = "RETRAINING REQUIRED" if report["retrain_needed"] else "HEALTHY"
    rows_html = ""
    for feat, info in report["data_drift"]["features"].items():
        badge = (
            '<span style="color:#dc2626;font-weight:700">DRIFT</span>'
            if info["drift_detected"]
            else '<span style="color:#16a34a;font-weight:700">OK</span>'
        )
        rows_html += (
            f"<tr><td>{feat}</td><td>{info['reference_mean']}</td>"
            f"<td>{info['current_mean']}</td><td>{info['relative_shift']*100:.1f}%</td>"
            f"<td>{info['ks_pvalue'] if info['ks_pvalue'] is not None else 'N/A'}</td>"
            f"<td>{badge}</td></tr>"
        )

    perf = report["performance_drift"]
    dq = report["data_quality"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>MLOps Monitoring Dashboard — Group 2</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 2rem; color: #1e293b; background: #f8fafc; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.5rem; margin-bottom: 1.5rem; }}
    .badge {{ display: inline-block; padding: 0.35rem 0.75rem; border-radius: 999px; color: #fff; background: {status_color}; font-weight: 700; font-size: 0.85rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin-top: 1rem; }}
    .kpi {{ background: #f1f5f9; border-radius: 8px; padding: 1rem; }}
    .kpi-label {{ font-size: 0.78rem; color: #64748b; text-transform: uppercase; }}
    .kpi-val {{ font-size: 1.35rem; font-weight: 700; margin-top: 0.25rem; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 0.75rem; }}
    th, td {{ text-align: left; padding: 0.6rem 0.75rem; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f8fafc; color: #475569; font-size: 0.85rem; }}
  </style>
</head>
<body>
  <div class="card">
    <h1>MLOps Monitoring Dashboard — Structural Defect Detection</h1>
    <p><strong>Group 2 (COS40007)</strong> &middot; Timestamp: {report['timestamp']} &middot; <span class="badge">{status_text}</span></p>
    <div class="grid">
      <div class="kpi"><div class="kpi-label">Data Quality</div><div class="kpi-val">{dq['status']} ({dq['checked_samples']} samples)</div></div>
      <div class="kpi"><div class="kpi-label">Data Drift</div><div class="kpi-val">{'DETECTED' if report['data_drift']['drift_detected'] else 'NONE'}</div></div>
      <div class="kpi"><div class="kpi-label">Baseline vs Current Dice</div><div class="kpi-val">{perf['baseline_dice']:.4f} &rarr; {perf['current_dice']:.4f}</div></div>
      <div class="kpi"><div class="kpi-label">Performance Change</div><div class="kpi-val">{perf['relative_change']*100:+.2f}%</div></div>
    </div>
  </div>
  <div class="card">
    <h2>Input Distribution Drift (Image &amp; Mask Features)</h2>
    <table>
      <tr><th>Feature</th><th>Reference Mean</th><th>Current Mean</th><th>Relative Shift</th><th>KS p-value</th><th>Status</th></tr>
      {rows_html}
    </table>
  </div>
</body>
</html>
"""


def main() -> None:
    mon_logger, drift_logger = setup_loggers()
    with PARAMS_PATH.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)

    processed_dir = REPO_ROOT / params["data"]["processed_dir"]
    mon_params = params["monitoring"]

    mon_logger.info("Running MLOps monitoring (data quality, data drift, performance drift)...")
    data_quality = check_data_quality(processed_dir)
    mon_logger.info(
        "Data quality: %s (%d samples, %d issues)",
        data_quality["status"],
        data_quality["checked_samples"],
        len(data_quality["issues"]),
    )

    ref_stats_path = REPO_ROOT / "artifacts" / "data" / "reference_stats.json"
    cur_stats_path = REPO_ROOT / "artifacts" / "data" / "current_stats.json"
    if ref_stats_path.exists() and cur_stats_path.exists():
        ref_samples = json.loads(ref_stats_path.read_text(encoding="utf-8")).get("samples", [])
        cur_samples = json.loads(cur_stats_path.read_text(encoding="utf-8")).get("samples", [])
        data_drift = detect_data_drift(ref_samples, cur_samples, mon_params)
    else:
        data_drift = {"drift_detected": False, "features": {}}
    drift_logger.info("Data drift detected=%s", data_drift["drift_detected"])

    eval_path = REPO_ROOT / "artifacts" / "metrics" / "evaluation_metrics.json"
    base_path = REPO_ROOT / "artifacts" / "metrics" / "baseline_metrics.json"
    cur_dice = 0.0
    base_dice = 0.0
    if eval_path.exists():
        cur_dice = float(json.loads(eval_path.read_text(encoding="utf-8"))["metrics"]["best_val_dice"])
    if base_path.exists():
        base_dice = float(json.loads(base_path.read_text(encoding="utf-8"))["metrics"]["best_val_dice"])
    else:
        base_dice = cur_dice

    rel_change = (cur_dice - base_dice) / abs(base_dice) if abs(base_dice) > 1e-8 else 0.0
    dice_thresh = float(mon_params["dice_drop_threshold"])
    perf_degraded = bool(rel_change < -dice_thresh)

    retrain_needed = bool(data_drift["drift_detected"] or perf_degraded)
    now_iso = datetime.now(timezone.utc).isoformat()

    report = {
        "timestamp": now_iso,
        "data_quality": data_quality,
        "data_drift": data_drift,
        "performance_drift": {
            "baseline_dice": round(base_dice, 6),
            "current_dice": round(cur_dice, 6),
            "relative_change": round(rel_change, 4),
            "threshold": dice_thresh,
            "degraded": perf_degraded,
        },
        "retrain_needed": retrain_needed,
    }

    reports_dir = REPO_ROOT / "reports"
    metrics_dir = REPO_ROOT / "artifacts" / "metrics"
    alerts_dir = REPO_ROOT / "monitoring" / "alerts"
    for d in (reports_dir, metrics_dir, alerts_dir):
        d.mkdir(parents=True, exist_ok=True)

    (reports_dir / "drift_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (metrics_dir / "monitoring_metrics.json").write_text(
        json.dumps(
            {
                "timestamp": now_iso,
                "data_quality_status": data_quality["status"],
                "data_drift_detected": data_drift["drift_detected"],
                "performance_degraded": perf_degraded,
                "current_dice": round(cur_dice, 6),
                "retrain_needed": retrain_needed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (reports_dir / "monitoring_dashboard.html").write_text(
        render_dashboard_html(report), encoding="utf-8"
    )
    (REPO_ROOT / "retrain_needed.txt").write_text(
        "true\n" if retrain_needed else "false\n", encoding="utf-8"
    )

    alerts_path = alerts_dir / "alerts.json"
    alerts = json.loads(alerts_path.read_text(encoding="utf-8")) if alerts_path.exists() else []
    if retrain_needed or data_quality["issues"]:
        alerts.append(
            {
                "timestamp": now_iso,
                "severity": "WARNING" if retrain_needed else "INFO",
                "data_drift": data_drift["drift_detected"],
                "performance_degraded": perf_degraded,
                "data_quality_issues": len(data_quality["issues"]),
            }
        )
    alerts_path.write_text(json.dumps(alerts, indent=2), encoding="utf-8")

    mon_logger.info("Monitoring complete: retrain_needed=%s", retrain_needed)


if __name__ == "__main__":
    main()
