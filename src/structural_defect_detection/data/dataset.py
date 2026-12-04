"""Stateless per-epoch augmentation makes resume independent of worker scheduling."""

from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, RandomSampler, WeightedRandomSampler

from ..config import ExperimentConfig, stable_hash
from .manifest import ManifestBuilder, load_arrays
from .yolo_cache import camera_size, score_path


def image_tensor(image: np.ndarray, mean, std) -> torch.Tensor:
    value = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255
    return (value - torch.tensor(mean)[:, None, None]) / torch.tensor(std)[:, None, None]


def downsample_patch(image, target, valid, size, min_crack_coverage):
    height, width = size
    output_size = (width, height)
    image = np.array(Image.fromarray(image).resize(output_size, Image.Resampling.BOX))
    coverage = np.asarray(
        Image.fromarray((target & valid).astype(np.float32)).resize(
            output_size, Image.Resampling.BOX
        )
    )
    validity = np.asarray(
        Image.fromarray(valid.astype(np.float32)).resize(output_size, Image.Resampling.BOX)
    )
    crack = coverage >= min_crack_coverage
    # Partly covered pixels below the threshold do not supply reliable background labels.
    return image, crack, (validity == 1) & ((coverage == 0) | crack)


class SegmentationDataset(Dataset):
    def __init__(self, records, config: ExperimentConfig, epoch: int = 0):
        self.records, self.config, self.epoch = records, config, epoch

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        source, row = self.records[index]
        image, target, valid = load_arrays(source, row)
        return self.transform(image, target, valid, source, row)

    def transform(self, image, target, valid, source, row):
        """Apply the training transforms to an annotated image, including raw-data probes."""
        cfg = self.config.data
        classes = self.config.model.classes
        original = image.shape[:2]
        seed = int(
            stable_hash([self.config.training.seed, self.epoch, source.name, row["sample_id"]])[
                :16
            ],
            16,
        )
        rng = np.random.default_rng(seed)
        h, w = cfg.size
        record = {"original_size": list(original), "mode": cfg.train_mode}
        distillation = self.config.training.distillation
        yolo = distillation.yolo if distillation is not None and row["split"] == "train" else None
        score_crop = None
        if cfg.train_mode == "resize":
            if yolo is not None:
                path = Path(yolo.cache_dir) / score_path(source, row)
                with Image.open(path) as handle:
                    mode = "RGB" if classes else "L"
                    if original != (h, w) or handle.mode != mode or handle.size != (w, h):
                        raise ValueError(f"YOLO scores must match the prepared ROI: {path}")
                    scores = torch.from_numpy(np.array(handle))
                    score_crop = scores.movedim(-1, 0) if classes else scores[None]
            image = image_tensor(image, cfg.mean, cfg.std)
            target = torch.from_numpy(target.copy()).float()[None]
            valid = torch.from_numpy(valid.copy())[None]
            image = F.interpolate(image[None], (h, w), mode="bilinear", align_corners=False)[0]
            target = F.interpolate(target[None], (h, w), mode="nearest")[0]
            valid = F.interpolate(valid[None].float(), (h, w), mode="nearest")[0].bool()
        else:
            # Crop uint8 arrays before normalization: a 4K source should not create
            # multiple full-size float32 copies for a small training patch.
            crop_h, crop_w = h, w
            resolution = cfg.resolution_augmentation
            if resolution is not None and row["split"] == "train":
                resolution_rng = np.random.default_rng([seed, 2])
                if resolution_rng.random() < resolution.probability:
                    if resolution.long_edges is not None:
                        edge = int(resolution_rng.choice(resolution.long_edges))
                        frame_size = camera_size(*original, edge)
                        if frame_size != original:
                            image, target, valid = downsample_patch(
                                image, target, valid, frame_size, resolution.min_crack_coverage
                            )
                            record.update(
                                resolution_scale=edge / max(original), resolution_long_edge=edge
                            )
                    else:
                        scale = float(resolution_rng.uniform(*resolution.scale_range))
                        candidate = round(h / scale), round(w / scale)
                        if candidate != (h, w) and all(
                            size <= available for size, available in zip(candidate, original)
                        ):
                            crop_h, crop_w = candidate
                            record["resolution_scale"] = scale
            frame_h, frame_w = image.shape[:2]
            pad = (0, max(0, w - frame_w), 0, max(0, h - frame_h))
            max_top, max_left = max(0, frame_h - crop_h), max(0, frame_w - crop_w)
            top = int(rng.integers(0, max_top + 1))
            left = int(rng.integers(0, max_left + 1))
            if cfg.foreground_crop_probability and row["split"] == "train":
                # Keep the original random draws for the crop and flips comparable across runs.
                foreground_rng = np.random.default_rng([seed, 1])
                region = np.s_[top : top + crop_h, left : left + crop_w]
                if (
                    foreground_rng.random() < cfg.foreground_crop_probability
                    and not (target[region] & valid[region]).any()
                ):
                    foreground = np.flatnonzero(target & valid)
                    if foreground.size:
                        y, x = divmod(int(foreground_rng.choice(foreground)), frame_w)
                        top = int(
                            foreground_rng.integers(max(0, y - crop_h + 1), min(y, max_top) + 1)
                        )
                        left = int(
                            foreground_rng.integers(max(0, x - crop_w + 1), min(x, max_left) + 1)
                        )
            region = np.s_[top : top + crop_h, left : left + crop_w]
            image, target, valid = image[region], target[region], valid[region]
            edge = record.get("resolution_long_edge")
            if yolo is not None and edge is not None:
                path = Path(yolo.cache_dir) / score_path(source, row, edge)
                with Image.open(path) as handle:
                    if handle.mode != "L" or handle.size != (frame_w, frame_h):
                        raise ValueError(f"YOLO scores must match the camera frame: {path}")
                    scores = np.array(handle)[region].copy()
                score_crop = F.pad(torch.from_numpy(scores)[None], pad)
            if (crop_h, crop_w) != (h, w):
                image, target, valid = downsample_patch(
                    image, target, valid, (h, w), resolution.min_crack_coverage
                )
            image = image_tensor(image, cfg.mean, cfg.std)
            target = torch.from_numpy(target.copy()).float()[None]
            valid = torch.from_numpy(valid.copy())[None]
            image, target, valid = (
                F.pad(image, pad),
                F.pad(target, pad),
                F.pad(valid, pad, value=False),
            )
            record.update({"crop": [top, left, crop_h, crop_w], "pad": list(pad)})
        flips = []
        if cfg.augment:
            for axis in (-1, -2):
                if rng.random() < 0.5:
                    image, target, valid = (x.flip(axis) for x in (image, target, valid))
                    flips.append(axis)
        record["flips"] = flips
        if classes:
            channel = classes.index(source.label_class)
            class_target = target.new_zeros((len(classes), h, w))
            class_valid = valid.new_zeros(class_target.shape)
            class_target[channel] = target[0]
            class_valid[channel] = valid[0]
            target, valid = class_target, class_valid
        sample = {
            "image": image,
            "target": target,
            "valid": valid,
            "metadata": {**row, "transform": record},
        }
        if yolo is not None:
            if score_crop is None:
                score_crop = torch.zeros_like(valid, dtype=torch.uint8)
            sample["yolo_scores"] = score_crop.flip(flips)
        return sample


def collate(samples):
    keys = ("image", "target", "valid")
    if "yolo_scores" in samples[0]:
        keys += ("yolo_scores",)
    return {key: torch.stack([s[key] for s in samples]) for key in keys} | {
        "metadata": [s["metadata"] for s in samples]
    }


class DataModule:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.records, self.report = ManifestBuilder(config.data).validate()

    def select(self, split: str):
        records = [(s, r) for s, r in self.records if r["split"] == split]
        if not records:
            raise ValueError(f"No samples for split {split}")
        return records

    def train_loader(self, epoch: int):
        records = self.select("train")
        dataset = SegmentationDataset(records, self.config, epoch)
        generator = torch.Generator().manual_seed(self.config.training.seed + epoch)
        counts = Counter(s.name for s, _ in records)
        if self.config.model.classes:
            # Keep every ROI once, then repeat the configured minority sources.
            indices = torch.arange(len(records))
            extras = []
            for source in self.config.data.sources:
                repeats = round(counts[source.name] * (source.weight - 1))
                if repeats:
                    pool = torch.tensor([i for i, (s, _) in enumerate(records) if s == source])
                    extras.append(pool[torch.randint(len(pool), (repeats,), generator=generator)])
            indices = torch.cat([indices, *extras])
            sampler = indices[torch.randperm(len(indices), generator=generator)].tolist()
        elif len(counts) == 1:
            sampler = RandomSampler(dataset, generator=generator)
        else:
            weights = [s.weight / counts[s.name] for s, _ in records]
            sampler = WeightedRandomSampler(
                weights, len(records), replacement=True, generator=generator
            )
        return DataLoader(
            dataset,
            batch_size=self.config.runtime.micro_batch,
            sampler=sampler,
            num_workers=self.config.runtime.workers,
            collate_fn=collate,
            generator=generator,
            persistent_workers=False,
            pin_memory=self.config.runtime.device.startswith("cuda"),
        )
