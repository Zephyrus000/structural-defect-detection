"""Rasterize the CUBIT-InSeg spalling polygons from the prepared YOLO ROI export."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

import numpy as np
from PIL import Image, ImageDraw

from structural_defect_detection.data.cubit_yolo import read_yolo_polygons
from structural_defect_detection.data.manifest import write_manifest

DATASET_ID = "cubit-inseg-spalling-roi"


def rasterize(label, destination):
    split = label.parent.name
    image = label.parents[2] / "images" / split / f"{label.stem}.jpg"
    with Image.open(image) as handle:
        width, height = handle.size
    if (width, height) != (512, 512):
        raise ValueError(f"Expected a 512-pixel prepared ROI: {image}")
    mask = Image.new("L", (width, height))
    draw = ImageDraw.Draw(mask)
    for category, coords in read_yolo_polygons(label, width, height, {0: "crack", 1: "spalling"}):
        if category == 1:
            points = np.asarray(coords).round().reshape(-1, 2).astype(int)
            draw.polygon([tuple(point) for point in points], fill=255)
    if not mask.getbbox():
        raise ValueError(f"Spalling ROI has no foreground: {label}")
    target_split = "validation" if split == "val" else split
    image_path = f"images/{target_split}/{image.name}"
    mask_path = f"masks/{target_split}/{label.stem}.png"
    try:
        os.link(image, destination / image_path)
    except OSError:
        copyfile(image, destination / image_path)
    mask.save(destination / mask_path)
    return {
        "sample_id": f"{target_split}/{label.stem}",
        "dataset_id": DATASET_ID,
        "split": target_split,
        "release": "cubit-inseg-spalling-roi-v1",
        "image": image_path,
        "mask": mask_path,
        "valid_mask": mask_path.replace("masks/", "valid_masks/", 1),
        "width": width,
        "height": height,
        "annotation_coverage": "masked",
        "source_image_id": label.stem.removeprefix("spalling-").rsplit("-roi", 1)[0],
        "domain": "structural_surface",
    }


def prepare(source, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(mkdtemp(dir=output.parent, prefix=f".{output.name}-"))
    full_coverage = Image.new("L", (512, 512), 255)
    full_coverage.save(stage / "valid.png")
    labels = []
    for split, target_split in (("train", "train"), ("val", "validation")):
        labels_for_split = sorted((source / "labels" / split).glob("spalling-*.txt"))
        if not labels_for_split:
            raise ValueError(f"No prepared spalling labels in {split}: {source}")
        labels.extend(labels_for_split)
        for folder in ("images", "masks"):
            (stage / folder / target_split).mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=8) as workers:
        records = list(workers.map(lambda label: rasterize(label, stage), labels, buffersize=64))
    for row in records:
        row["valid_mask"] = "valid.png"
    write_manifest(stage / "manifest.csv", records)
    stage.rename(output)
    print(f"Prepared {len(records)} spalling ROIs in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".cache/cubit_seg_roi_3class/dataset"))
    parser.add_argument("--output", type=Path, default=Path(".cache/cubit_spalling_roi_512_ready"))
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
