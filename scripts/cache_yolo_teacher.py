"""Cache YOLO crack scores from train frames on the student camera grids."""

import argparse
import json
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data.manifest import pixel_hash, read_manifest, safe_path
from structural_defect_detection.data.yolo_cache import camera_size, score_path
from structural_defect_detection.inference import tile_starts
from structural_defect_detection.utils import file_hash

TILE_SIZE = 512
OVERLAP = 128
DETECTION_FLOOR = 0.01
NMS_IOU = 0.7
MAX_DETECTIONS = 300


def predict_scores(model, rgb, device, batch_size):
    height, width = rgb.shape[:2]
    scores = np.zeros((height, width), dtype=np.float32)
    positions = [
        (y, x)
        for y in tile_starts(height, TILE_SIZE, OVERLAP)
        for x in tile_starts(width, TILE_SIZE, OVERLAP)
    ]
    for start in range(0, len(positions), batch_size):
        batch = positions[start : start + batch_size]
        images = []
        for y, x in batch:
            region = rgb[y : y + TILE_SIZE, x : x + TILE_SIZE, ::-1]
            tile = np.full((TILE_SIZE, TILE_SIZE, 3), 114, dtype=np.uint8)
            tile[: region.shape[0], : region.shape[1]] = region
            images.append(tile)
        results = model.predict(
            images, imgsz=TILE_SIZE, device=device, conf=DETECTION_FLOOR, iou=NMS_IOU,
            retina_masks=True, max_det=MAX_DETECTIONS, verbose=False,
        )
        for (y, x), result in zip(batch, results, strict=True):
            if result.masks is None or len(result.masks.data) == 0:
                continue
            confidence = result.boxes.conf[:, None, None]
            combined = (confidence * result.masks.data).amax(dim=0).float().cpu().numpy()
            view = scores[y : y + TILE_SIZE, x : x + TILE_SIZE]
            np.maximum(view, combined[: view.shape[0], : view.shape[1]], out=view)
    return np.rint(scores * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--machine")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")

    cfg = ConfigLoader.load(args.config, args.machine)
    if cfg.training.distillation is None or cfg.training.distillation.yolo is None:
        parser.error("--config must enable YOLO distillation")
    yolo = cfg.training.distillation.yolo
    digest = file_hash(args.checkpoint)
    if digest != yolo.checkpoint_sha256:
        raise ValueError("Checkpoint hash does not match the configured YOLO teacher")
    try:
        import ultralytics
    except ImportError as exc:
        raise RuntimeError("Install Ultralytics in the cache-generation environment") from exc

    output = Path(yolo.cache_dir)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".build.lock"), timeout=0):
        if (output / "index.json").exists():
            raise FileExistsError(f"YOLO cache already exists: {output}")
        model = ultralytics.YOLO(str(args.checkpoint))
        if model.task != "segment" or model.names != {0: "crack"}:
            raise ValueError("YOLO checkpoint must segment a single crack class")
        edges = cfg.data.resolution_augmentation.long_edges
        for edge in edges:
            (output / str(edge)).mkdir(exist_ok=True)
        index = {
            "version": 1, "checkpoint_sha256": digest,
            "recipe": {
                "long_edges": edges, "resample": "BOX", "tile": TILE_SIZE, "overlap": OVERLAP,
                "confidence_floor": DETECTION_FLOOR, "iou": NMS_IOU, "max_det": MAX_DETECTIONS,
                "ultralytics": ultralytics.__version__, "score": "uint8 max instance confidence",
            },
            "maps": {},
        }
        image_hashes = set()
        for source in cfg.data.sources:
            root = Path(source.root)
            rows = [row for row in read_manifest(safe_path(root, source.manifest)) if row["split"] == "train"]
            for i, row in enumerate(rows, 1):
                with Image.open(safe_path(root, row["image"])) as photo:
                    photo = photo.convert("RGB")
                original = (photo.height, photo.width)
                if original != (int(row["height"]), int(row["width"])):
                    raise ValueError(f"Incorrect source frame shape: {row['sample_id']}")
                image_hashes.add(pixel_hash(np.array(photo)))
                for edge in edges:
                    height, width = camera_size(*original, edge)
                    if (height, width) == original:
                        continue
                    rgb = np.asarray(photo.resize((width, height), Image.Resampling.BOX))
                    scores = predict_scores(model, rgb, args.device, args.batch)
                    relative = score_path(source, row, edge)
                    path = output / relative
                    Image.fromarray(scores).save(path)
                    index["maps"][relative] = {
                        "source_image_id": row["source_image_id"], "sha256": file_hash(path),
                    }
                if i % 100 == 0 or i == len(rows):
                    print(f"{source.name}: cached {i}/{len(rows)} training frames", flush=True)
        index["image_hashes"] = sorted(image_hashes)
        temporary = output / "index.tmp"
        temporary.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "index.json")
        print(f"Saved {len(index['maps'])} score maps in {output}", flush=True)


if __name__ == "__main__":
    main()
