"""Draft CUBIT-Det moisture masks with SAM 2.1 Large and the original YOLO boxes."""

import argparse
import csv
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps
from pycocotools import mask as coco_mask

from structural_defect_detection.runtime import device_lock
from structural_defect_detection.utils import file_hash, write_json

from .sam import SamSettings, add_sam_arguments, sam_settings

DEFAULT_DATASET = Path("data/CUBIT-Det/prepared/yolo_v1")
SPLITS = ("train", "val", "test")
MOISTURE_CLASS = 2


def read_prompts(dataset: Path, class_id: int = MOISTURE_CLASS):
    """Collect valid YOLO box prompts and check that each source image exists."""
    rows = []
    for split in SPLITS:
        for label in sorted((dataset / "labels" / split).glob("*.txt")):
            for index, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
                fields = line.split()
                if not fields or fields[0] != str(class_id):
                    continue
                box = tuple(map(float, fields[1:]))
                if len(box) != 4 or not all(0 <= value <= 1 for value in box) or min(box[2:]) <= 0:
                    raise ValueError(f"Invalid moisture bbox: {label}:{index}")
                image = f"images/{split}/{label.stem}.jpg"
                if not (dataset / image).is_file():
                    raise FileNotFoundError(dataset / image)
                rows.append({"split": split, "image": image, "line": index, "yolo_bbox": box})
    if not rows:
        raise ValueError("No moisture boxes in CUBIT-Det")
    return rows


def pilot_prompts(rows):
    selected = []
    for split in SPLITS:
        by_size = sorted(
            (row for row in rows if row["split"] == split),
            key=lambda row: row["yolo_bbox"][2] * row["yolo_bbox"][3],
        )
        used = set()
        for percentile in (0.15, 0.50, 0.85):
            index = round((len(by_size) - 1) * percentile)
            for row in by_size[index:] + by_size[:index]:
                if row["image"] not in used:
                    selected.append(row)
                    used.add(row["image"])
                    break
    return selected


def box_and_crop(box, image_size):
    width, height = image_size
    cx, cy, scale_w, scale_h = box
    x0 = max(0, math.floor((cx - scale_w / 2) * width))
    y0 = max(0, math.floor((cy - scale_h / 2) * height))
    x1 = min(width, math.ceil((cx + scale_w / 2) * width))
    y1 = min(height, math.ceil((cy + scale_h / 2) * height))
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"Empty box after clipping: {box}, {image_size}")
    dx = max(16, math.ceil(0.15 * (x1 - x0)))
    dy = max(16, math.ceil(0.15 * (y1 - y0)))
    return (x0, y0, x1, y1), (
        max(0, x0 - dx),
        max(0, y0 - dy),
        min(width, x1 + dx),
        min(height, y1 + dy),
    )


def predict_mask(predictor, photo, row):
    bbox, roi = box_and_crop(row["yolo_bbox"], photo.size)
    crop = photo.crop(roi)
    x0, y0, x1, y1 = bbox
    local = x0 - roi[0], y0 - roi[1], x1 - roi[0], y1 - roi[1]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(np.array(crop))
        masks, scores, _ = predictor.predict(
            box=np.asarray(local, dtype=np.float32), multimask_output=True
        )
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError(f"No valid SAM result for {row['image']}:{row['line']}")
    idx = int(np.argmax(scores))
    mask = masks[idx].astype(bool)
    if mask.shape != (crop.height, crop.width):
        raise ValueError(f"SAM mask size differs from its ROI: {row['image']}")
    area = int(mask.sum())
    inside = int(mask[local[1] : local[3], local[0] : local[2]].sum())
    coverage = inside / ((x1 - x0) * (y1 - y0))
    outside = (area - inside) / area if area else 0
    score = float(scores[idx])
    flags = []
    if not area:
        flags.append("empty")
    if score < 0.75:
        flags.append("low_model_score")
    if outside > 0.15:
        flags.append("outside_bbox")
    if coverage < 0.05 or coverage > 0.95:
        flags.append("extreme_coverage")
    result = {
        **row,
        "bbox_xyxy": bbox,
        "roi_xyxy": roi,
        "mask_pixels": area,
        "sam_predicted_iou": score,
        "bbox_coverage": coverage,
        "mask_outside_bbox": outside,
        "review_priority": ",".join(flags),
        "human_reviewed": False,
    }
    return result, mask, crop, local


def preview_tile(crop, mask, local, record):
    panel = Image.new("RGB", (430, 300), "#18212b")
    overlay = Image.composite(
        Image.blend(crop, Image.new("RGB", crop.size, "#3bf4f0"), 0.40),
        crop,
        Image.fromarray(mask.astype(np.uint8) * 255),
    )
    draw = ImageDraw.Draw(overlay)
    draw.rectangle(local, outline="#ffdf60", width=max(2, round(max(crop.size) / 175)))
    thumbnail = ImageOps.contain(overlay, (418, 260), Image.Resampling.LANCZOS)
    panel.paste(thumbnail, ((430 - thumbnail.width) // 2, 6 + (260 - thumbnail.height) // 2))
    font = ImageFont.truetype("arial.ttf", 16)
    label = f"{record['split']} / {Path(record['image']).stem} / box {record['line']}"
    ImageDraw.Draw(panel).text(
        (9, 272),
        f"{label}   SAM {record['sam_predicted_iou']:.2f}",
        fill="#f4f8f9",
        font=font,
    )
    return panel


def export(rows, output, preview, dataset: Path, class_id: int, settings: SamSettings):
    """Run SAM prompts and publish masks, COCO annotations, and provenance."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(dir=output.parent, prefix=f".{output.name}-"))
    print(f"Preparing {len(rows)} moisture boxes in {staging}", flush=True)
    predictor = settings.load_predictor()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    categories = [{"id": class_id, "name": "moisture"}]
    coco = {split: {"images": [], "annotations": [], "categories": categories} for split in SPLITS}
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["image"]].append(row)

    records, tiles = [], []
    for image_id, (relative, prompts) in enumerate(grouped.items(), 1):
        with Image.open(dataset / relative) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        split = prompts[0]["split"]
        coco[split]["images"].append(
            {
                "id": image_id,
                "file_name": relative,
                "width": photo.width,
                "height": photo.height,
            }
        )
        for row in prompts:
            result, mask, crop, local = predict_mask(predictor, photo, row)
            filename = f"masks/{split}/{Path(relative).stem}-box{row['line']:03d}.png"
            path = staging / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(path)
            records.append({**result, "mask": filename})
            if result["mask_pixels"]:
                x0, y0, x1, y1 = result["roi_xyxy"]
                full = np.zeros((photo.height, photo.width), dtype=np.uint8, order="F")
                full[y0:y1, x0:x1] = mask
                encoded = coco_mask.encode(full)
                coco[split]["annotations"].append(
                    {
                        "id": len(records),
                        "image_id": image_id,
                        "category_id": class_id,
                        "segmentation": {
                            "size": encoded["size"],
                            "counts": encoded["counts"].decode("ascii"),
                        },
                        "area": result["mask_pixels"],
                        "bbox": coco_mask.toBbox(encoded).tolist(),
                        "iscrowd": 0,
                        "annotation_source": "sam2.1_large_bbox_prompt",
                        "human_reviewed": False,
                    }
                )
            if preview:
                tiles.append(preview_tile(crop, mask, local, result))
        if image_id % 25 == 0 or image_id == len(grouped):
            print(
                f"Processed {image_id}/{len(grouped)} images, {len(records)}/{len(rows)} boxes",
                flush=True,
            )

    for split, annotations in coco.items():
        write_json(staging / f"instances_{split}.json", annotations)
    with (staging / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    if tiles:
        collage = Image.new("RGB", (430 * 3, 300 * math.ceil(len(tiles) / 3)), "#18212b")
        for i, tile in enumerate(tiles):
            collage.paste(tile, ((i % 3) * 430, (i // 3) * 300))
        collage.save(staging / "preview.png")
    summary = {
        "dataset": str(dataset),
        "checkpoint": str(settings.checkpoint),
        "checkpoint_sha256": file_hash(settings.checkpoint),
        "mode": "pilot" if preview else "full",
        "class_id": class_id,
        "boxes_by_split": dict(Counter(row["split"] for row in records)),
        "images_by_split": {split: len(d["images"]) for split, d in coco.items()},
        "masks_exported": sum(len(d["annotations"]) for d in coco.values()),
        "review_priority": sum(bool(row["review_priority"]) for row in records),
        "flag_counts": dict(
            Counter(flag for row in records for flag in row["review_priority"].split(",") if flag)
        ),
        "median_model_score": median(row["sam_predicted_iou"] for row in records),
        "peak_gpu_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "peak_gpu_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        "elapsed_seconds": round(perf_counter() - started, 1),
        "human_reviewed": False,
    }
    write_json(staging / "summary.json", summary)
    staging.rename(output)
    print(summary, flush=True)


def main(argv=None):
    """Read CLI options and generate masks for the full dataset or a pilot."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_sam_arguments(parser)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--class-id", type=int, default=MOISTURE_CLASS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args(argv)
    settings = sam_settings(args)
    dataset = args.dataset.resolve()
    output = args.output or settings.cache / ("pilot" if args.pilot else "full")
    rows = read_prompts(dataset, args.class_id)
    with device_lock(settings.device):
        export(
            pilot_prompts(rows) if args.pilot else rows, output, args.pilot,
            dataset, args.class_id, settings,
        )


if __name__ == "__main__":
    main()
