"""Prepare CUBIT-InSeg detector crops and fine-tune YOLO11n-seg on them."""

import argparse
import math
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from filelock import FileLock
from shapely.geometry import Polygon, box
from shapely.validation import make_valid
from ultralytics import YOLO, settings
from ultralytics.utils import USER_CONFIG_DIR

from structural_defect_detection.config import SourceConfig
from structural_defect_detection.data.cubit_yolo import read_yolo_polygons
from structural_defect_detection.data.manifest import load_arrays, read_manifest, write_manifest
from structural_defect_detection.utils import file_hash, write_json

SIZE = 512
DETECTOR_SIZE = 960
DETECTOR_CONF = 0.25
MINING_CONF = 0.10
SOURCE = SourceConfig(name="cubit-inseg", root="data/CUBIT-InSeg", manifest="prepared/crack_v1/manifest.csv")
ROI_SOURCE = "cubit-inseg-roi"
PROFILE = Path("configs/ultralytics/cubit_yolo11n_seg_roi_512.yaml")


def polygon_parts(geometry):
    if geometry.geom_type == "Polygon" and geometry.area > 0:
        yield geometry
    elif hasattr(geometry, "geoms"):
        for child in geometry.geoms:
            yield from polygon_parts(child)


def load_frame(row):
    image, target, valid = load_arrays(SOURCE, row)
    height, width = target.shape
    split = "val" if row["split"] == "validation" else row["split"]
    label = Path(SOURCE.root) / split / "labels" / (Path(row["image"]).stem + ".txt")
    shapes = []
    for category, points in read_yolo_polygons(label, width, height, {0: "crack", 1: "spalling"}):
        if category == 0:
            geometry = Polygon(list(zip(points[::2], points[1::2], strict=True)))
            shapes.extend(polygon_parts(geometry if geometry.is_valid else make_valid(geometry)))
    return row, image, target, valid, shapes


def predicted_crops(detector, image, mining):
    height, width = image.shape[:2]
    source = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    (result,) = detector.predict(
        source, imgsz=DETECTOR_SIZE, rect=False, conf=MINING_CONF if mining else DETECTOR_CONF,
        iou=0.70, device=0, quantize=32, classes=[0], max_det=300, verbose=False,
    )
    for x0, y0, x1, y1, confidence, _ in result.boxes.data.cpu().tolist():
        dx, dy = max(16, (x1 - x0) * .15), max(16, (y1 - y0) * .15)
        bounds = (
            max(0, math.floor(x0 - dx)), max(0, math.floor(y0 - dy)),
            min(width, math.ceil(x1 + dx)), min(height, math.ceil(y1 + dy)),
        )
        if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
            yield bounds, confidence


def clipped_labels(shapes, bounds, left, top, width, height):
    x0, y0, x1, y1 = bounds
    clip = box(*bounds)
    sx, sy = width / (x1 - x0), height / (y1 - y0)
    labels = []
    for shape in shapes:
        if not shape.intersects(clip):
            continue
        for part in polygon_parts(shape.intersection(clip)):
            if part.interiors:
                return None
            if part.area * sx * sy < 1:
                continue
            coords = [
                (min(1.0, max(0.0, (left + sx * (x - x0)) / SIZE)),
                 min(1.0, max(0.0, (top + sy * (y - y0)) / SIZE)))
                for x, y in part.exterior.coords[:-1]
            ]
            if len(set(coords)) >= 3:
                labels.append("0 " + " ".join(f"{v:.8f}" for point in coords for v in point))
    return labels


def write_frame(output, detector, frame, counts):
    row, image, target, valid, shapes = frame
    train = row["split"] == "train"
    split = "train" if train else "val"
    boxes = list(predicted_crops(detector, image, mining=train))
    counts[f"{split}_frames_without_demo_boxes"] += not any(c >= DETECTOR_CONF for _, c in boxes)
    records = []
    mined = set()
    for index, (bounds, confidence) in enumerate(boxes):
        x0, y0, x1, y1 = bounds
        region = np.s_[y0:y1, x0:x1]
        positive = bool(target[region].any())
        if confidence < DETECTOR_CONF and (positive or bounds in mined):
            continue
        mined.add(bounds)
        if not valid[region].all():
            counts[f"{split}_ignored_roi"] += 1
            continue

        gain = SIZE / max(x1 - x0, y1 - y0)
        width, height = max(1, round((x1 - x0) * gain)), max(1, round((y1 - y0) * gain))
        left, top = (SIZE - width) // 2, (SIZE - height) // 2
        content = np.s_[top:top + height, left:left + width]
        labels = clipped_labels(shapes, bounds, left, top, width, height)
        interp = cv2.INTER_AREA if gain < 1 else cv2.INTER_LINEAR
        mask_interp = cv2.INTER_AREA if gain < 1 else cv2.INTER_NEAREST
        coverage = cv2.resize(target[region].astype(np.float32), (width, height), interpolation=mask_interp)
        foreground = coverage >= .20
        if labels is None or bool(labels) != positive or bool(foreground.any()) != positive:
            counts[f"{split}_unrepresentable_roi"] += 1
            continue

        photo = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        photo[content] = cv2.resize(image[region], (width, height), interpolation=interp)
        mask = np.full((SIZE, SIZE), 128, dtype=np.uint8)
        mask[content] = np.where(foreground, 255, np.where(coverage > 0, 128, 0))
        stem = f"{Path(row['image']).stem}-roi{index:03d}"
        image_path, mask_path = f"images/{split}/{stem}.jpg", f"masks/{split}/{stem}.png"
        bgr = cv2.cvtColor(photo, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(output / image_path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 97]):
            raise OSError(f"Cannot write {image_path}")
        if not cv2.imwrite(str(output / mask_path), mask):
            raise OSError(f"Cannot write {mask_path}")
        label_text = "\n".join(labels) + ("\n" if labels else "")
        (output / "labels" / split / f"{stem}.txt").write_text(label_text, encoding="utf-8")
        counts[f"{split}_positive" if positive else f"{split}_negative"] += 1
        if confidence < DETECTOR_CONF:
            counts[f"{split}_mined_negative"] += 1
        records.append({
            **row, "sample_id": f"{row['split']}/{stem}", "dataset_id": ROI_SOURCE,
            "image": image_path, "mask": mask_path, "valid_mask": "",
            "width": SIZE, "height": SIZE, "roi_xyxy": bounds,
            "confidence": confidence, "original_sample_id": row["sample_id"],
        })
    return records


def prepare_dataset(root, checkpoint, workers):
    manifest = Path(SOURCE.root) / SOURCE.manifest
    recipe = {
        "detector_sha256": file_hash(checkpoint), "source_manifest_sha256": file_hash(manifest),
        "imgsz": SIZE, "detector_imgsz": DETECTOR_SIZE, "confidence": DETECTOR_CONF,
        "negative_mining_confidence": MINING_CONF,
    }
    dataset = root / "dataset"
    if dataset.exists():
        existing = yaml.safe_load((dataset / "audit.json").read_text(encoding="utf-8"))
        if existing["recipe"] != recipe:
            raise ValueError(f"Dataset at {dataset} was prepared with a different recipe")
        return dataset / "data.yaml"
    rows = [row for row in read_manifest(manifest) if row["split"] in {"train", "validation"}]
    groups = {}
    for row in rows:
        original = row["source_image_id"]
        if not original or groups.setdefault(original, row["split"]) != row["split"]:
            raise ValueError(f"Missing parent image identity or split overlap in {row['sample_id']}")

    staging = Path(tempfile.mkdtemp(dir=root, prefix="roi-preparing-"))
    detector = YOLO(str(checkpoint))
    if detector.task != "detect" or detector.names.get(0) != "crack":
        raise ValueError("The detector must produce crack boxes at class ID 0")
    for folder in ("images", "labels", "masks"):
        for split in ("train", "val"):
            (staging / folder / split).mkdir(parents=True)
    counts = Counter()
    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        frames = pool.map(load_frame, rows, buffersize=workers)
        for index, frame in enumerate(frames, 1):
            records.extend(write_frame(staging, detector, frame, counts))
            if index % 100 == 0 or index == len(rows):
                print(f"ROI preparation {index}/{len(rows)} source frames", flush=True)
    if not counts["train_positive"] or not counts["val_positive"]:
        raise ValueError(f"No positive training or validation crops at {staging}")
    write_manifest(staging / "manifest.csv", records)
    write_json(staging / "roi_positions.json", records)
    write_json(staging / "audit.json", {
        "recipe": recipe, "source_images": dict(Counter(r["split"] for r in rows)),
        "counts": dict(counts),
    })
    profile = {"path": dataset.as_posix(), "train": "images/train", "val": "images/val", "names": {0: "crack"}}
    (staging / "data.yaml").write_text(yaml.safe_dump(profile), encoding="utf-8")
    staging.rename(dataset)
    print(f"ROI audit: {dict(counts)}", flush=True)
    return dataset / "data.yaml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(".cache/cubit_seg_roi_512"))
    parser.add_argument("--detector", required=True, type=Path)
    parser.add_argument("--teacher", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    profile = yaml.safe_load(PROFILE.read_text(encoding="utf-8"))
    font = Path("C:/Windows/Fonts/arial.ttf")
    cached_font = USER_CONFIG_DIR / "Arial.ttf"
    if font.is_file() and not cached_font.exists():
        shutil.copyfile(font, cached_font)
    settings.update({
        key: False for key in ("clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "wandb")
        if key in settings
    })
    weights = root / "runs" / profile["name"] / "weights"
    with FileLock(".cache/device-locks/cuda-0.lock", timeout=0):
        if args.resume:
            YOLO(str(weights / "last.pt")).train(resume=True)
            return
        if weights.parent.exists() and not args.prepare_only:
            raise FileExistsError(f"{weights.parent} exists. Use --resume for an interrupted run.")
        data_path = prepare_dataset(root, args.detector, profile["workers"])
        if args.prepare_only:
            return
        torch.cuda.empty_cache()
        model = YOLO(str(args.teacher))
        if model.task != "segment" or model.names != {0: "crack"}:
            raise ValueError("The initial checkpoint must be a single-class crack segmenter")
        print(f"Fine-tuning YOLO11n-seg for {profile['epochs']} epochs on {data_path}", flush=True)
        model.train(**profile, data=str(data_path), project=str(root / "runs"))


if __name__ == "__main__":
    main()
