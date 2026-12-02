"""CUBIT-Det YOLO boxes, official splits, COCO manifests and aligned augmentation."""

import io
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset

from ..config import stable_hash
from ..data.manifest import pixel_hash, safe_path
from ..utils import file_hash, write_json

SPLITS = {"train": "train2017", "validation": "val2017", "test": "test2017"}


def read_boxes(path, class_count, dropped=None):
    boxes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"Expected YOLO class cx cy width height: {path}:{line_number}")
        cls = int(parts[0])
        coords = np.asarray([float(v) for v in parts[1:]])
        if not 0 <= cls < class_count or not np.isfinite(coords).all():
            raise ValueError(f"Invalid class/coordinates: {path}:{line_number}")
        cx, cy, width, height = coords
        if np.any(coords < 0) or np.any(coords > 1):
            raise ValueError(f"Invalid normalized box: {path}:{line_number}")
        if min(width, height) == 0:
            if dropped is not None:
                dropped.append(
                    {
                        "label": str(path),
                        "line": line_number,
                        "reason": "zero-area box",
                        "annotation": line,
                    }
                )
            continue
        xyxy = np.array([cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2])
        # YOLO export rounds coordinates to six decimal places at image edges.
        if xyxy.min() < -1e-5 or xyxy.max() > 1 + 1e-5:
            raise ValueError(f"Box extends outside image: {path}:{line_number}")
        boxes.append((cls + 1, np.clip(xyxy, 0, 1).tolist()))
    return boxes


def audit_release(cfg):
    root = Path(cfg.data.root)
    seen, splits, dropped = {}, {}, []
    for split, folder in SPLITS.items():
        listing = root / ("val.txt" if split == "validation" else f"{split}.txt")
        ids = [Path(v.strip()).stem for v in listing.read_text().splitlines() if v.strip()]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate sample IDs in {listing}")
        labels = root / "labels" / folder
        if {p.stem for p in labels.glob("*.txt")} != set(ids):
            raise ValueError(f"Split list and label files differ: {split}")
        images = {
            p.stem: p
            for p in (root / "images" / folder).glob("*")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        }
        counts, negatives = Counter(), 0
        for sample in ids:
            if sample in seen:
                raise ValueError(f"Sample {sample} overlaps {seen[sample]} and {split}")
            seen[sample] = split
            boxes = read_boxes(labels / f"{sample}.txt", len(cfg.data.classes), dropped)
            counts.update(cls for cls, _ in boxes)
            negatives += not boxes
        splits[split] = {
            "images_expected": len(ids),
            "images_available": len(set(images) & set(ids)),
            "missing_images": sorted(set(ids) - images.keys()),
            "unexpected_images": sorted(images.keys() - set(ids)),
            "boxes_by_class": {name: counts[i + 1] for i, name in enumerate(cfg.data.classes)},
            "negative_images": negatives,
        }
    return {
        "task": "detection",
        "classes": cfg.data.classes,
        "dropped_annotations": dropped,
        "splits": splits,
        "ready": all(
            not s["missing_images"] and not s["unexpected_images"] for s in splits.values()
        ),
    }


def prepare(cfg):
    report = audit_release(cfg)
    root = Path(cfg.data.root)
    output = safe_path(root, cfg.data.prepared)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "release_audit.json", report)
    if not report["ready"]:
        raise ValueError(f"Missing CUBIT-Det images; see {output / 'release_audit.json'}")
    categories = [{"id": i + 1, "name": name} for i, name in enumerate(cfg.data.classes)]
    documents, hashes, duplicate_groups = {}, defaultdict(list), []
    next_id = 1
    for split, folder in SPLITS.items():
        listing = root / ("val.txt" if split == "validation" else f"{split}.txt")
        paths = {
            p.stem: p
            for p in (root / "images" / folder).iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        }
        images, annotations = [], []
        for sample in sorted(v.strip() for v in listing.read_text().splitlines() if v.strip()):
            sample = Path(sample).stem
            path = paths[sample]
            with Image.open(path) as handle:
                rgb = handle.convert("RGB")
                width, height = rgb.size
                digest = pixel_hash(np.asarray(rgb))
            hashes[digest].append((split, sample))
            image_id = next_id
            next_id += 1
            images.append(
                {
                    "id": image_id,
                    "file_name": path.relative_to(root).as_posix(),
                    "width": width,
                    "height": height,
                    "sample_id": sample,
                    "sha256": file_hash(path),
                    "pixel_hash": digest,
                }
            )
            for cls, xyxy in read_boxes(
                root / "labels" / folder / f"{sample}.txt", len(categories)
            ):
                x1, y1, x2, y2 = np.array(xyxy) * [width, height, width, height]
                box = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": cls,
                        "bbox": box,
                        "area": box[2] * box[3],
                        "iscrowd": 0,
                    }
                )
        documents[split] = {
            "info": {"dataset": "CUBIT-Det", "license": "CC-BY-4.0"},
            "images": images,
            "annotations": annotations,
            "categories": categories,
        }
    for group in hashes.values():
        if len(group) > 1:
            duplicate_groups.append(group)
    report["exact_duplicate_groups"] = duplicate_groups
    report["cross_split_duplicates"] = [g for g in duplicate_groups if len({s for s, _ in g}) > 1]
    write_json(output / "release_audit.json", report)
    if report["cross_split_duplicates"]:
        raise ValueError("Decoded images overlap splits; review release_audit.json before training")
    for split, document in documents.items():
        write_json(output / f"instances_{split}.json", document)
    write_json(
        output / "prepared_identity.json",
        {
            "task": "detection",
            "annotations": {
                split: file_hash(output / f"instances_{split}.json") for split in SPLITS
            },
        },
    )
    return report


class DetectionDataset(Dataset):
    def __init__(self, cfg, split, epoch=0):
        self.cfg, self.split, self.epoch = cfg, split, epoch
        self.root = Path(cfg.data.root)
        self.path = safe_path(self.root, cfg.data.prepared) / f"instances_{split}.json"
        with redirect_stdout(io.StringIO()):
            self.coco = COCO(str(self.path))
        expected = [{"id": i + 1, "name": name} for i, name in enumerate(cfg.data.classes)]
        if self.coco.dataset["categories"] != expected:
            raise ValueError("Prepared classes differ from detection config")
        self.ids = sorted(self.coco.imgs)
        if not self.ids:
            raise ValueError(f"Empty detection split: {split}")

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        row = self.coco.imgs[image_id]
        with Image.open(safe_path(self.root, row["file_name"])) as handle:
            rgb = np.array(handle.convert("RGB"))
        height, width = rgb.shape[:2]
        if (width, height) != (row["width"], row["height"]):
            raise ValueError(f"Image dimensions changed: {row['file_name']}")
        annotations = self.coco.imgToAnns[image_id]
        boxes = torch.tensor([a["bbox"] for a in annotations], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)
        if self.split == "train" and self.cfg.data.augment:
            seed = int(stable_hash([self.cfg.training.seed, self.epoch, image_id])[:16], 16)
            if np.random.default_rng(seed).random() < 0.5:
                image = image.flip(-1)
                boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
        return image, {
            "boxes": boxes,
            "labels": torch.tensor([a["category_id"] for a in annotations], dtype=torch.int64),
            "image_id": torch.tensor(image_id),
        }


def collate_detection(batch):
    images, targets = zip(*batch, strict=True)
    return list(images), list(targets)


def detection_loader(cfg, split, epoch=0):
    return DataLoader(
        DetectionDataset(cfg, split, epoch),
        batch_size=cfg.runtime.micro_batch,
        shuffle=split == "train",
        num_workers=cfg.runtime.workers,
        pin_memory=cfg.runtime.device.startswith("cuda"),
        collate_fn=collate_detection,
        generator=torch.Generator().manual_seed(cfg.training.seed + epoch),
    )


def validate_prepared(cfg):
    import json

    folder = safe_path(Path(cfg.data.root), cfg.data.prepared)
    committed = json.loads((folder / "prepared_identity.json").read_text(encoding="utf-8"))
    actual = {s: file_hash(folder / f"instances_{s}.json") for s in SPLITS}
    if committed.get("task") != "detection" or committed.get("annotations") != actual:
        raise ValueError(
            "Prepared detection files changed or preparation was interrupted; rerun prepare"
        )
    datasets = {s: DetectionDataset(cfg, s) for s in SPLITS}
    hashes, counts = {}, {}
    for split, dataset in datasets.items():
        for row in dataset.coco.imgs.values():
            path = safe_path(dataset.root, row["file_name"])
            if file_hash(path) != row["sha256"]:
                raise ValueError(f"Image content changed: {path}")
            previous = hashes.setdefault(row["pixel_hash"], split)
            if previous != split:
                raise ValueError("Prepared detection images overlap splits")
        counts[split] = len(dataset)
    return {
        "splits": counts,
        "data_hash": stable_hash({s: file_hash(d.path) for s, d in datasets.items()}),
        "classes": cfg.data.classes,
    }
