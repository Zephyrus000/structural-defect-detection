"""Preprocess and version CiF crack-segmentation data for the MLOps pipeline."""

from __future__ import annotations

import csv
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from ..data.manifest import safe_path
from ..utils import file_hash
from ..workflows.prepare_cif import DEFAULT_PREPARATION, CifPreparation
from .workspace import Workspace, stage_parser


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
    image_path = safe_path(root, row["image"])
    mask_path = safe_path(root, row["mask"])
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


def ensure_base_dataset(
    processed_dir: Path, cached_dir: Path, preparation: CifPreparation, logger: logging.Logger
) -> None:
    """Reuse an available manifest or materialize the configured CiF sample."""
    manifest_path = processed_dir / "manifest.csv"
    if manifest_path.exists():
        logger.info("Using existing processed dataset at %s", processed_dir)
        return

    if preparation == DEFAULT_PREPARATION and (cached_dir / "manifest.csv").exists():
        logger.info("Copying cached CiF dataset from %s to %s", cached_dir, processed_dir)
        processed_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cached_dir, processed_dir)
        return

    logger.info("Preparing CiF dataset at %s", processed_dir)
    preparation.prepare(processed_dir)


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
                target = safe_path(processed_dir, rel)
                src = safe_path(incoming_csv.parent, rel)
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


def run(workspace: Workspace, *, archive: bool = False) -> None:
    """Prepare or merge incoming data and record the resulting dataset version."""
    logger = workspace.logger("preprocess", "training.log")
    params = workspace.load_params()
    processed_dir = workspace.root / params["data"]["processed_dir"]
    incoming_candidates = [
        workspace.root / params["data"]["incoming_dir"] / "new_data.csv",
        workspace.root / "data" / "new_data.csv",
    ]

    data = params["data"]
    preparation = CifPreparation(
        crop_size=data.get("crop_size", DEFAULT_PREPARATION.crop_size),
        ph_window=data.get("ph_window", DEFAULT_PREPARATION.ph_window),
        train_samples=data.get("train_samples", DEFAULT_PREPARATION.train_samples),
        val_samples=data.get("val_samples", DEFAULT_PREPARATION.val_samples),
    )
    cached_dir = workspace.root / data.get("smoke_cache_dir", ".cache/cif-studio7")
    ensure_base_dataset(processed_dir, cached_dir, preparation, logger)

    total_added = 0
    for candidate in incoming_candidates:
        if candidate.exists():
            total_added += merge_incoming_data(processed_dir, candidate, archive, logger)

    manifest_path = processed_dir / "manifest.csv"
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    stats = [compute_sample_stats(processed_dir, row) for row in rows]
    data_hash = file_hash(manifest_path)[:12]

    # Centralized artifacts
    preproc_dir = workspace.artifacts / "preprocessing"
    data_art_dir = workspace.artifacts / "data"
    meta_dir = workspace.artifacts / "metadata"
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


def main(argv=None, *, default_root: Path | None = None) -> None:
    """Parse command-line settings and execute the preprocess_new_data stage."""
    parser = stage_parser(__doc__, default_root)
    parser.add_argument("--archive", action="store_true", help="Archive incoming CSV after merge")
    args = parser.parse_args(argv)
    run(Workspace(args.root.resolve(), args.params), archive=args.archive)


if __name__ == "__main__":
    main()
