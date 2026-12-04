"""Select CUBIT-Det train pseudo-masks that agree across box prompts."""

import argparse
import ast
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
import torch
from filelock import FileLock
from label_cubit_moisture_sam import CACHE, CHECKPOINT, MODEL_CONFIG
from PIL import Image, ImageOps

from structural_defect_detection.utils import file_hash, write_json

MIN_SCORE = 0.80
MIN_AGREEMENT = 0.75
BOX_JITTER = 0.03


def check_prompts(predictor, photo, source, row):
    roi = ast.literal_eval(row["roi_xyxy"])
    left, top, right, bottom = ast.literal_eval(row["bbox_xyxy"])
    crop = ImageOps.mirror(photo.crop(roi))
    with Image.open(source / row["mask"]) as raw:
        anchor = np.asarray(raw.convert("L"))[:, ::-1] > 0
    if anchor.shape != (crop.height, crop.width):
        raise ValueError(f"Mask size does not match ROI: {row['mask']}")

    box = np.array([roi[2] - right, top - roi[1], roi[2] - left, bottom - roi[1]])
    dx = (right - left) * BOX_JITTER
    dy = (bottom - top) * BOX_JITTER
    inset = np.array([dx, dy, -dx, -dy])
    bounds = [crop.width, crop.height, crop.width, crop.height]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        predictor.set_image(np.array(crop))
        for name, prompt in (("inset", box + inset), ("expanded", box - inset)):
            masks, scores, _ = predictor.predict(
                box=np.clip(prompt, 0, bounds).astype(np.float32), multimask_output=True
            )
            if not len(scores) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid SAM result: {row['mask']}")
            idx = int(scores.argmax())
            candidate = masks[idx].astype(bool, copy=False)
            intersection = int(np.count_nonzero(anchor & candidate))
            union = int(np.count_nonzero(anchor | candidate))
            row[f"{name}_score"] = float(scores[idx])
            row[f"{name}_iou"] = intersection / union if union else 0.0


def export(source, output, limit):
    if output.exists():
        raise FileExistsError(output)
    started = perf_counter()
    origin = json.loads((source / "summary.json").read_text(encoding="utf-8"))
    if not CHECKPOINT.is_file() or file_hash(CHECKPOINT) != origin["checkpoint_sha256"]:
        raise ValueError("SAM checkpoint does not match the source masks")
    dataset = Path(origin["dataset"])
    coco = json.loads((source / "instances_train.json").read_text(encoding="utf-8"))
    images = {image["file_name"]: image for image in coco["images"]}
    annotations = {annotation["id"]: annotation for annotation in coco["annotations"]}
    grouped = defaultdict(list)
    with (source / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        for annotation_id, row in enumerate(csv.DictReader(handle), start=1):
            if row["split"] == "train":
                if int(row["mask_pixels"]):
                    annotation = annotations[annotation_id]
                    if (annotation["image_id"], annotation["area"]) != (
                        images[row["image"]]["id"],
                        int(row["mask_pixels"]),
                    ):
                        raise ValueError(f"COCO and manifest disagree: {row['mask']}")
                grouped[row["image"]].append({"annotation_id": annotation_id, **row})

    sys.path.extend([str(CACHE / "sam2"), str(CACHE / "deps")])
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    torch.set_num_threads(4)
    predictor = SAM2ImagePredictor(
        build_sam2(MODEL_CONFIG, str(CHECKPOINT), device="cuda", apply_postprocessing=False)
    )
    kept_ids, records = set(), []
    groups = list(grouped.items())[:limit]
    for index, (filename, rows) in enumerate(groups, start=1):
        with Image.open(dataset / filename) as raw:
            photo = ImageOps.exif_transpose(raw).convert("RGB")
        for row in rows:
            row.update(inset_score=None, inset_iou=None, expanded_score=None, expanded_iou=None)
            if row["review_priority"]:
                row["qc_result"] = "source_geometry_or_score_flag"
            elif float(row["sam_predicted_iou"]) < MIN_SCORE:
                row["qc_result"] = "low_source_score"
            else:
                check_prompts(predictor, photo, source, row)
                if min(row["inset_score"], row["expanded_score"]) < MIN_SCORE:
                    row["qc_result"] = "low_perturbed_score"
                elif min(row["inset_iou"], row["expanded_iou"]) < MIN_AGREEMENT:
                    row["qc_result"] = "low_prompt_agreement"
                else:
                    row["qc_result"] = "pass"
        use_image = all(row["qc_result"] == "pass" for row in rows)
        for row in rows:
            row["included_for_train"] = use_image
            if use_image:
                kept_ids.add(row["annotation_id"])
        records.extend(rows)
        if index % 50 == 0 or index == len(groups):
            print(f"{index}/{len(groups)} images, {len(kept_ids)} masks selected", flush=True)

    kept_annotations = [row for row in coco["annotations"] if row["id"] in kept_ids]
    kept_images = {row["image_id"] for row in kept_annotations}
    coco["annotations"] = kept_annotations
    coco["images"] = [image for image in coco["images"] if image["id"] in kept_images]
    summary = {
        "dataset": str(dataset),
        "source": str(source),
        "checkpoint_sha256": origin["checkpoint_sha256"],
        "split": "train",
        "images_checked": len(groups),
        "masks_checked": len(records),
        "images_selected": len(kept_images),
        "masks_selected": len(kept_annotations),
        "qc_counts": dict(Counter(row["qc_result"] for row in records)),
        "min_sam_score": MIN_SCORE,
        "min_prompt_iou": MIN_AGREEMENT,
        "box_jitter_fraction_per_edge": BOX_JITTER,
        "human_reviewed": False,
        "elapsed_seconds": round(perf_counter() - started, 1),
    }
    staging = Path(mkdtemp(dir=output.parent, prefix=f".{output.name}-"))
    with (staging / "qc_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(staging / "instances_train.json", coco)
    write_json(staging / "summary.json", summary)
    staging.rename(output)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true", help="Check the first eight train images")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("SAM 2.1 inference requires CUDA with BF16")
    with FileLock(".cache/device-locks/cuda-0.lock", timeout=0):
        output = CACHE / ("auto_qc_pilot" if args.pilot else "auto_qc")
        export(CACHE / "full", output, limit=8 if args.pilot else None)
