"""Provenance and spatial contract for cached YOLO foreground scores."""

import json
from pathlib import Path

from ..config import stable_hash
from ..utils import file_hash
from .manifest import safe_path


def camera_size(height: int, width: int, long_edge: int) -> tuple[int, int]:
    scale = min(1, long_edge / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def score_path(source, row, long_edge: int | None = None) -> str:
    key = stable_hash([source.name, row["sample_id"]])
    folder = "roi" if long_edge is None else str(long_edge)
    return f"{folder}/{key}.png"


def yolo_checkpoint_digest(yolo) -> str:
    actual = file_hash(Path(yolo.checkpoint)) if yolo.checkpoint else yolo.checkpoint_sha256
    if not actual or (yolo.checkpoint_sha256 and yolo.checkpoint_sha256 != actual):
        raise ValueError("YOLO teacher checkpoint does not match the configured SHA-256")
    return actual


def verify_yolo_cache(config, records, image_hashes: set[str]) -> str:
    yolo = config.training.distillation.yolo
    root = Path(yolo.cache_dir)
    manifest = root / "index.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"YOLO score cache missing {manifest}; run scripts/cache_yolo_teacher.py"
        )
    index = json.loads(manifest.read_text(encoding="utf-8"))
    roi_grid = config.data.train_mode == "resize"
    classes = config.model.classes
    expected_version = 3 if classes else 2 if roi_grid else 1
    if index.get("version") != expected_version or index.get(
        "checkpoint_sha256"
    ) != yolo_checkpoint_digest(yolo):
        raise ValueError("YOLO cache provenance is incompatible with the configured checkpoint")
    # The report contains all eligible train image hashes, including exact duplicates just once.
    if set(index["image_hashes"]) != image_hashes:
        raise ValueError("YOLO cache source images differ from the validated training split")
    if roi_grid and index.get("size") != list(config.data.size):
        raise ValueError("YOLO ROI cache dimensions differ from the student input")
    if classes and index.get("classes") != list(classes):
        raise ValueError("YOLO ROI cache class order differs from the student")
    for source, row in records:
        h, w = int(row["height"]), int(row["width"])
        if roi_grid:
            relative = score_path(source, row)
            entry = index["maps"].get(relative)
            image = safe_path(Path(source.root), row["image"])
            if (
                (h, w) != config.data.size
                or not entry
                or entry["source_image_id"] != row["source_image_id"]
                or entry["image_sha256"] != file_hash(image)
            ):
                raise ValueError(f"YOLO ROI score map missing or mismatched: {row['sample_id']}")
            if file_hash(root / relative) != entry["sha256"]:
                raise ValueError(f"YOLO score map changed after generation: {relative}")
            continue
        for edge in config.data.resolution_augmentation.long_edges:
            if camera_size(h, w, edge) == (h, w):
                continue
            relative = score_path(source, row, edge)
            entry = index["maps"].get(relative)
            if not entry or entry["source_image_id"] != row["source_image_id"]:
                raise ValueError(
                    f"YOLO score map missing or mismatched: {row['sample_id']} at {edge}"
                )
            if file_hash(root / relative) != entry["sha256"]:
                raise ValueError(f"YOLO score map changed after generation: {relative}")
    return stable_hash(index)
