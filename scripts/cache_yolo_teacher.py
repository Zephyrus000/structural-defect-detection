"""Cache YOLO teacher scores on the student camera or ROI grid."""

import argparse
import json
from contextlib import nullcontext
from itertools import batched
from pathlib import Path

import numpy as np
from filelock import FileLock
from PIL import Image

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data.manifest import pixel_hash, read_manifest, safe_path
from structural_defect_detection.data.yolo_cache import (
    camera_size,
    score_path,
    yolo_checkpoint_digest,
)
from structural_defect_detection.inference import tile_starts
from structural_defect_detection.utils import file_hash, write_json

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
            images,
            imgsz=TILE_SIZE,
            device=device,
            conf=DETECTION_FLOOR,
            iou=NMS_IOU,
            retina_masks=True,
            max_det=MAX_DETECTIONS,
            verbose=False,
        )
        for (y, x), result in zip(batch, results, strict=True):
            if result.masks is None or len(result.masks.data) == 0:
                continue
            confidence = result.boxes.conf[:, None, None]
            combined = (confidence * result.masks.data).amax(dim=0).float().cpu().numpy()
            view = scores[y : y + TILE_SIZE, x : x + TILE_SIZE]
            np.maximum(view, combined[: view.shape[0], : view.shape[1]], out=view)
    return np.rint(scores * 255).astype(np.uint8)


def cache_rois(cfg, model, output, digest, device, batch_size):
    height, width = cfg.data.size
    classes = cfg.model.classes
    (output / "roi").mkdir(exist_ok=True)
    maps, image_hashes = {}, set()
    for source in cfg.data.sources:
        root = Path(source.root)
        rows = [r for r in read_manifest(safe_path(root, source.manifest)) if r["split"] == "train"]
        cached = 0
        for batch in batched(rows, batch_size):
            paths = [safe_path(root, row["image"]) for row in batch]
            frames = []
            for path, row in zip(paths, batch, strict=True):
                with Image.open(path) as photo:
                    frame = np.asarray(photo.convert("RGB"))
                if frame.shape[:2] != (height, width) or (
                    int(row["height"]),
                    int(row["width"]),
                ) != (height, width):
                    raise ValueError(
                        f"Expected an already prepared ROI of size {cfg.data.size}: {path}"
                    )
                image_hashes.add(pixel_hash(frame))
                frames.append(np.ascontiguousarray(frame[:, :, ::-1]))
            results = model.predict(
                frames,
                imgsz=(height, width),
                rect=False,
                device=device,
                conf=DETECTION_FLOOR,
                iou=NMS_IOU,
                retina_masks=True,
                max_det=MAX_DETECTIONS,
                verbose=False,
            )
            for row, path, result in zip(batch, paths, results, strict=True):
                shape = (height, width, len(classes)) if classes else (height, width)
                scores = np.zeros(shape, dtype=np.uint8)
                if result.masks is not None and len(result.masks.data):
                    weighted = result.boxes.conf[:, None, None] * result.masks.data
                    if classes:
                        for channel in range(len(classes)):
                            instances = weighted[result.boxes.cls.long() == channel]
                            if len(instances):
                                union = instances.amax(0).float().cpu().numpy()
                                scores[..., channel] = np.rint(union * 255).astype(np.uint8)
                    else:
                        scores = np.rint(weighted.amax(0).float().cpu().numpy() * 255).astype(
                            np.uint8
                        )
                if scores.shape != shape:
                    raise ValueError(f"YOLO score grid differs from the ROI: {path}")
                relative = score_path(source, row)
                destination = output / relative
                Image.fromarray(scores).save(destination)
                maps[relative] = {
                    "source_image_id": row["source_image_id"],
                    "image_sha256": file_hash(path),
                    "sha256": file_hash(destination),
                }
            cached += len(batch)
            if cached == len(rows) or cached % 256 < len(batch):
                print(f"{source.name}: cached {cached}/{len(rows)} training ROIs", flush=True)
    if not maps:
        raise ValueError("No training ROI score maps were generated")
    index = {
        "version": 3 if classes else 2,
        "checkpoint_sha256": digest,
        "size": list(cfg.data.size),
        "image_hashes": sorted(image_hashes),
        "maps": maps,
        "recipe": {"confidence_floor": DETECTION_FLOOR, "iou": NMS_IOU, "max_det": MAX_DETECTIONS},
    }
    if classes:
        index["classes"] = list(classes)
    write_json(output / "index.json", index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--machine")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")

    cfg = ConfigLoader.load(args.config, args.machine)
    if cfg.training.distillation is None or cfg.training.distillation.yolo is None:
        parser.error("--config must enable YOLO distillation")
    yolo = cfg.training.distillation.yolo
    checkpoint = args.checkpoint or (Path(yolo.checkpoint) if yolo.checkpoint else None)
    if checkpoint is None:
        parser.error("Provide --checkpoint or set the YOLO checkpoint in the config")
    digest = file_hash(checkpoint)
    if digest != yolo_checkpoint_digest(yolo):
        raise ValueError("Checkpoint hash does not match the configured YOLO teacher")
    try:
        import ultralytics
    except ImportError as exc:
        raise RuntimeError("Install Ultralytics in the cache-generation environment") from exc

    output = Path(yolo.cache_dir)
    output.mkdir(parents=True, exist_ok=True)
    device_index = args.device.removeprefix("cuda:")
    device_lock = nullcontext()
    if device_index.isdecimal():
        locks = Path(".cache/device-locks")
        locks.mkdir(parents=True, exist_ok=True)
        device_lock = FileLock(str(locks / f"cuda-{device_index}.lock"), timeout=0)
    with device_lock, FileLock(str(output / ".build.lock"), timeout=0):
        if (output / "index.json").exists():
            raise FileExistsError(f"YOLO cache already exists: {output}")
        model = ultralytics.YOLO(str(checkpoint))
        expected = dict(enumerate(cfg.model.classes or ("crack",)))
        if model.task != "segment" or model.names != expected:
            raise ValueError(f"YOLO teacher must segment the configured classes: {expected}")
        if cfg.data.train_mode == "resize":
            cache_rois(cfg, model, output, digest, args.device, args.batch)
            return
        edges = cfg.data.resolution_augmentation.long_edges
        for edge in edges:
            (output / str(edge)).mkdir(exist_ok=True)
        index = {
            "version": 1,
            "checkpoint_sha256": digest,
            "recipe": {
                "long_edges": edges,
                "resample": "BOX",
                "tile": TILE_SIZE,
                "overlap": OVERLAP,
                "confidence_floor": DETECTION_FLOOR,
                "iou": NMS_IOU,
                "max_det": MAX_DETECTIONS,
                "ultralytics": ultralytics.__version__,
                "score": "uint8 max instance confidence",
            },
            "maps": {},
        }
        image_hashes = set()
        for source in cfg.data.sources:
            root = Path(source.root)
            rows = [
                row
                for row in read_manifest(safe_path(root, source.manifest))
                if row["split"] == "train"
            ]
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
                        "source_image_id": row["source_image_id"],
                        "sha256": file_hash(path),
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
