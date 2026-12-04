"""Prepared YOLO detection splits and fixed rectangular image transforms."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_convert

from ...utils import file_hash

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
Annotation = tuple[int, float, float, float, float]


def image_files(folder: Path) -> tuple[Path, ...]:
    return tuple(
        sorted(
            path
            for path in folder.rglob("*")
            if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
        )
    )


def _label_path(image: Path) -> Path:
    parts = list(image.parts)
    try:
        index = len(parts) - 1 - parts[::-1].index("images")
    except ValueError as error:
        raise ValueError(f"Expected an 'images' directory in {image}") from error
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def _annotations(path: Path, classes: int) -> tuple[Annotation, ...]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing label file {path}; use an empty file for a negative image"
        )
    annotations = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        try:
            cls, x, y, w, h = fields
            row = int(cls), float(x), float(y), float(w), float(h)
        except ValueError as error:
            raise ValueError(
                f"Expected class and four box coordinates in {path}:{number}"
            ) from error
        cls, x, y, w, h = row
        if not 0 <= cls < classes:
            raise ValueError(f"Class ID {cls} is outside 0..{classes - 1} in {path}:{number}")
        if not all(math.isfinite(value) and 0 <= value <= 1 for value in (x, y, w, h)):
            raise ValueError(f"Expected normalized xywh coordinates in {path}:{number}")
        if w <= 0 or h <= 0:
            raise ValueError(f"Expected a positive box size in {path}:{number}")
        annotations.append(row)
    return tuple(annotations)


@dataclass(frozen=True)
class YoloData:
    names: tuple[str, ...]
    splits: dict[str, tuple[Path, ...]]
    _folders: dict[str, Path]
    _labels: dict[Path, tuple[Annotation, ...]]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "YoloData":
        path = Path(path).resolve()
        spec = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        if not isinstance(spec, dict):
            raise ValueError(f"Expected a YOLO dataset mapping in {path}")
        names = spec.get("names")
        if isinstance(names, dict):
            keys = [str(i) for i in range(len(names))]
            names_by_id = {str(index): name for index, name in names.items()}
            if set(keys) != set(names_by_id) or len(names_by_id) != len(names):
                raise ValueError("YOLO class IDs must be contiguous and start at zero")
            names = [names_by_id[key] for key in keys]
        if (
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) or not name.strip() for name in names)
        ):
            raise ValueError("Expected YOLO class names")
        if len(set(names)) != len(names) or spec.get("nc", len(names)) != len(names):
            raise ValueError("YOLO class names must be unique and match nc")

        base = path.parent / spec.get("path", ".")
        splits, folders, labels = {}, {}, {}
        label_paths = set()
        for split in SPLITS:
            folder = spec.get(split)
            if not isinstance(folder, str) or not folder:
                raise ValueError(f"Expected an image directory for YOLO split {split}")
            folders[split] = (base / folder).resolve()
            images = image_files(folders[split])
            if not images:
                raise ValueError(f"Empty YOLO split {split} at {folders[split]}")
            splits[split] = images
            for image in images:
                label = _label_path(image)
                if label in label_paths:
                    raise ValueError(f"Multiple images use the same label file {label}")
                label_paths.add(label)
                labels[image] = _annotations(label, len(names))
        return cls(tuple(names), splits, folders, labels)

    @property
    def num_classes(self) -> int:
        return len(self.names)

    def fingerprint(self) -> str:
        """Hash content and logical split paths so the identity survives relocation."""
        digest = hashlib.sha256(json.dumps(self.names).encode())
        for split in SPLITS:
            for image in self.splits[split]:
                row = (
                    split,
                    image.relative_to(self._folders[split]).as_posix(),
                    file_hash(image),
                    file_hash(_label_path(image)),
                )
                digest.update(json.dumps(row).encode())
        return digest.hexdigest()


def _size(image_size: tuple[int, int]) -> tuple[int, int]:
    height, width = image_size
    if any(type(value) is not int or value < 32 or value % 32 for value in (height, width)):
        raise ValueError("YOLO image height and width must be positive multiples of 32")
    return height, width


@dataclass(frozen=True)
class Letterbox:
    original_shape: tuple[int, int]
    image_size: tuple[int, int]
    scale: tuple[float, float]
    pad: tuple[int, int]

    def to_input(self, boxes: torch.Tensor) -> torch.Tensor:
        sx, sy = self.scale
        left, top = self.pad
        return boxes * boxes.new_tensor([sx, sy, sx, sy]) + boxes.new_tensor([left, top, left, top])

    def to_original(self, boxes: torch.Tensor) -> torch.Tensor:
        sx, sy = self.scale
        left, top = self.pad
        height, width = self.original_shape
        boxes = (boxes - boxes.new_tensor([left, top, left, top])) / boxes.new_tensor(
            [sx, sy, sx, sy]
        )
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        return boxes


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def letterbox(image: Image.Image, image_size: tuple[int, int]) -> tuple[torch.Tensor, Letterbox]:
    height, width = _size(image_size)
    original_width, original_height = image.size
    gain = min(width / original_width, height / original_height)
    resized_width = max(1, round(original_width * gain))
    resized_height = max(1, round(original_height * gain))
    left, top = (width - resized_width) // 2, (height - resized_height) // 2
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (114, 114, 114))
    canvas.paste(resized, (left, top))
    pixels = torch.from_numpy(np.array(canvas)).permute(2, 0, 1).float().div_(255)
    transform = Letterbox(
        (original_height, original_width),
        (height, width),
        (resized_width / original_width, resized_height / original_height),
        (left, top),
    )
    return pixels, transform


class YoloDataset(Dataset):
    def __init__(self, data: YoloData, split: str, image_size: tuple[int, int], augment: bool):
        self.split = "val" if split == "validation" else split
        if self.split not in data.splits:
            raise ValueError(f"Unknown YOLO split {split}")
        self.images = data.splits[self.split]
        self.labels = tuple(data._labels[image] for image in self.images)
        self.image_size = _size(image_size)
        self.augment = augment and self.split == "train"

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> dict:
        path = self.images[index]
        rgb = load_rgb(path)
        width, height = rgb.size
        labels = torch.tensor(self.labels[index], dtype=torch.float32).reshape(-1, 5)
        classes, xywh = labels[:, 0:1], labels[:, 1:]
        boxes = box_convert(
            xywh * xywh.new_tensor([width, height, width, height]), "cxcywh", "xyxy"
        )
        boxes[:, 0::2].clamp_(0, width)
        boxes[:, 1::2].clamp_(0, height)
        if self.augment and torch.rand(()).item() < 0.5:
            rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            boxes[:, 0::2] = width - boxes[:, [2, 0]]
        image, transform = letterbox(rgb, self.image_size)
        h, w = self.image_size
        normalized = box_convert(transform.to_input(boxes), "xyxy", "cxcywh") / boxes.new_tensor(
            [w, h, w, h]
        )
        return {
            "img": image,
            "cls": classes,
            "bboxes": normalized,
            "original_boxes": boxes,
            "transform": transform,
            "path": str(path),
            "image_id": index + 1,
        }


def _collate(samples: list[dict]) -> dict:
    return {
        "img": torch.stack([sample["img"] for sample in samples]),
        "cls": torch.cat([sample["cls"] for sample in samples]),
        "bboxes": torch.cat([sample["bboxes"] for sample in samples]),
        "batch_idx": torch.repeat_interleave(
            torch.arange(len(samples)),
            torch.tensor([len(sample["cls"]) for sample in samples]),
        ),
        "targets": [
            {
                "boxes": sample["original_boxes"],
                "labels": sample["cls"].reshape(-1).long(),
                "transform": sample["transform"],
                "path": sample["path"],
                "image_id": sample["image_id"],
            }
            for sample in samples
        ],
    }


def build_loader(
    data: YoloData,
    split: str,
    image_size: tuple[int, int],
    batch_size: int,
    *,
    workers: int = 0,
    seed: int = 0,
    augment: bool = False,
    pin_memory: bool = False,
) -> DataLoader:
    return DataLoader(
        YoloDataset(data, split, image_size, augment),
        batch_size=batch_size,
        shuffle=split == "train",
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=_collate,
        generator=torch.Generator().manual_seed(seed),
    )


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        **batch,
        **{
            key: batch[key].to(device, non_blocking=True)
            for key in ("img", "cls", "bboxes", "batch_idx")
        },
    }
