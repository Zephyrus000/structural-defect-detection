"""Preprocess and version CiF crack-segmentation data for the MLOps pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = REPO_ROOT / "params.yaml"


def setup_logger() -> logging.Logger:
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("preprocess_new_data")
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


def load_params() -> dict:
    with PARAMS_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def laplacian_variance(gray: np.ndarray) -> float:
    """Compute 3x3 discrete Laplacian variance as a blur/sharpness metric."""
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def compute_sample_stats(root: Path, row: dict[str, str]) -> dict:
    image_path = root / row["image"]
    mask_path = root / row["mask"]
    with Image.open(image_path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        width, height = img.size
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

    with Image.open(mask_path) as msk:
        mask_arr = np.asarray(msk)
    valid = mask_arr != 128
    crack_ratio = float((mask_arr[valid] == 255).mean()) if valid.any() else 0.0

    return {
        "sample_id": row["sample_id"],
        "split": row["split"],
        "width": int(width),
        "height": int(height),
        "brightness_mean": float(gray.mean()),
        "contrast_std": float(gray.std()),
        "blur_laplacian": laplacian_variance(gray),
        "crack_pixel_ratio": crack_ratio,
    }


def ensure_base_dataset(processed_dir: Path, logger: logging.Logger) -> None:
    manifest_path = processed_dir / "manifest.csv"
    if manifest_path.exists():
        logger.info("Using existing processed dataset at %s", processed_dir)
        return

    cached_dir = REPO_ROOT / ".cache" / "cif-studio7"
    if (cached_dir / "manifest.csv").exists():
        logger.info("Copying cached CiF dataset from %s to %s", cached_dir, processed_dir)
        processed_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cached_dir, processed_dir)
        return

    logger.info("Preparing CiF dataset via .github/scripts/prepare_cif.py ...")
    prepare_script = REPO_ROOT / ".github" / "scripts" / "prepare_cif.py"
    subprocess.run(
        [sys.executable, str(prepare_script), "--output", str(processed_dir)],
        check=True,
        cwd=str(REPO_ROOT),
    )


def merge_incoming_data(
    processed_dir: Path,
    incoming_csv: Path,
    archive: bool,
    logger: logging.Logger,
) -> int:
    if not incoming_csv.exists():
        logger.info("No incoming data file found at %s", incoming_csv)
        return 0

    manifest_path = processed_dir / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        existing_rows = list(reader)

    existing_ids = {row["sample_id"] for row in existing_rows}
    added = 0

    with incoming_csv.open("r", encoding="utf-8", newline="") as handle:
        incoming_reader = csv.DictReader(handle)
        for row in incoming_reader:
            sample_id = (row.get("sample_id") or "").strip()
            if not sample_id or sample_id in existing_ids:
                continue
            # Copy referenced local files if they live next to incoming_csv
            valid_row = True
            for col in ("image", "mask", "valid_mask"):
                rel = (row.get(col) or "").strip()
                if not rel:
                    continue
                target = processed_dir / rel
                src = incoming_csv.parent / rel
                if not target.exists() and src.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, target)
                if not target.exists():
                    logger.warning("Skipping %s: missing file %s", sample_id, rel)
                    valid_row = False
                    break
            if not valid_row:
                continue
            merged = {k: row.get(k, "") for k in fieldnames}
            existing_rows.append(merged)
            existing_ids.add(sample_id)
            added += 1

    if added > 0:
        with manifest_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(existing_rows)
        logger.info("Merged %d new samples into %s", added, manifest_path)
    else:
        logger.info("Incoming file %s had 0 new unique valid samples", incoming_csv)

    if archive:
        archive_dir = processed_dir / "archive"
        archive_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        dest = archive_dir / f"{incoming_csv.stem}_{stamp}.csv"
        shutil.move(str(incoming_csv), str(dest))
        logger.info("Archived incoming data to %s", dest)

    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Archive incoming CSV after merge")
    args = parser.parse_args()

    logger = setup_logger()
    params = load_params()
    processed_dir = REPO_ROOT / params["data"]["processed_dir"]
    incoming_candidates = [
        REPO_ROOT / params["data"]["incoming_dir"] / "new_data.csv",
        REPO_ROOT / "data" / "new_data.csv",
    ]

    ensure_base_dataset(processed_dir, logger)

    total_added = 0
    for candidate in incoming_candidates:
        if candidate.exists():
            total_added += merge_incoming_data(processed_dir, candidate, args.archive, logger)

    manifest_path = processed_dir / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    stats = [compute_sample_stats(processed_dir, row) for row in rows]
    manifest_bytes = manifest_path.read_bytes()
    data_hash = hashlib.sha256(manifest_bytes).hexdigest()[:12]

    # Centralized artifacts
    preproc_dir = REPO_ROOT / "artifacts" / "preprocessing"
    data_art_dir = REPO_ROOT / "artifacts" / "data"
    meta_dir = REPO_ROOT / "artifacts" / "metadata"
    for d in (preproc_dir, data_art_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    feature_columns = [
        "width",
        "height",
        "brightness_mean",
        "contrast_std",
        "blur_laplacian",
        "crack_pixel_ratio",
    ]
    (preproc_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2), encoding="utf-8"
    )

    current_stats_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "data_version": f"v-{data_hash}",
        "num_samples": len(stats),
        "new_samples_added": total_added,
        "samples": stats,
    }
    (data_art_dir / "current_stats.json").write_text(
        json.dumps(current_stats_payload, indent=2), encoding="utf-8"
    )
    ref_stats_path = data_art_dir / "reference_stats.json"
    if not ref_stats_path.exists():
        ref_stats_path.write_text(json.dumps(current_stats_payload, indent=2), encoding="utf-8")

    (meta_dir / "data_version.txt").write_text(
        f"v-{data_hash} | samples={len(stats)} | updated={datetime.now(timezone.utc).isoformat()}\n",
        encoding="utf-8",
    )
    logger.info("Data preparation complete: v-%s (%d samples)", data_hash, len(stats))


if __name__ == "__main__":
    main()
