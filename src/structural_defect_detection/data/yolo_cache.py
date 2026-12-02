"""Provenance and spatial contract for cached YOLO foreground scores."""

import json
from pathlib import Path

from ..config import stable_hash
from ..utils import file_hash


def camera_size(height: int, width: int, long_edge: int) -> tuple[int, int]:
    scale = min(1, long_edge / max(height, width))
    return max(1, round(height * scale)), max(1, round(width * scale))


def score_path(source, row, long_edge: int) -> str:
    key = stable_hash([source.name, row["sample_id"]])
    return f"{long_edge}/{key}.png"


def verify_yolo_cache(config, records, image_hashes: set[str]) -> str:
    yolo = config.training.distillation.yolo
    root = Path(yolo.cache_dir)
    manifest = root / "index.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"YOLO score cache missing {manifest}; run scripts/cache_yolo_teacher.py")
    index = json.loads(manifest.read_text(encoding="utf-8"))
    if index.get("version") != 1 or index.get("checkpoint_sha256") != yolo.checkpoint_sha256:
        raise ValueError("YOLO cache provenance is incompatible with the configured checkpoint")
    # The report contains all eligible train image hashes, including exact duplicates just once.
    if set(index["image_hashes"]) != image_hashes:
        raise ValueError("YOLO cache source images differ from the validated training split")
    for source, row in records:
        h, w = int(row["height"]), int(row["width"])
        for edge in config.data.resolution_augmentation.long_edges:
            if camera_size(h, w, edge) == (h, w):
                continue
            relative = score_path(source, row, edge)
            entry = index["maps"].get(relative)
            if not entry or entry["source_image_id"] != row["source_image_id"]:
                raise ValueError(f"YOLO score map missing or mismatched: {row['sample_id']} at {edge}")
            if file_hash(root / relative) != entry["sha256"]:
                raise ValueError(f"YOLO score map changed after generation: {relative}")
    return stable_hash(index)
