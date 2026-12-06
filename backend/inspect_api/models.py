"""Load and warm checkpoint-backed model adapters for inspection.

Heavy imports (ultralytics, torch, the repo package) happen inside the loaders so the pipeline and
API can be imported and tested without them.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from structural_defect_detection.roi import PAD_VALUE

from .pipeline import CLASS_LABELS, PRESETS, ROI_SIZE, InspectionGeometry

DETECT_ARGS = dict(rect=False, conf=0.25, iou=0.70, max_det=300, quantize=32, verbose=False)
SEGMENT_ARGS = dict(classes=[0], conf=0.25, retina_masks=True, quantize=32, verbose=False)


def _ultralytics_device(device):
    return "cpu" if str(device) == "cpu" else int(device)


class YoloDetector:
    """Run Ultralytics on an explicitly padded, normalized RGB tensor."""

    def __init__(self, weights: Path, device, options=None):
        from ultralytics import YOLO

        self.model, self.device = YOLO(str(weights)), _ultralytics_device(device)
        self.options = DETECT_ARGS | (options or {})
        names = {int(k): v for k, v in self.model.names.items()}
        if self.model.task != "detect" or names != CLASS_LABELS:
            raise ValueError(f"detector must be a detect model with classes {CLASS_LABELS}, got "
                             f"task={self.model.task} names={names}")

    def __call__(self, rgb: np.ndarray, imgsz: tuple):
        import torch

        height, width = rgb.shape[:2]
        input_height, input_width = imgsz
        if height > input_height or width > input_width:
            raise ValueError(f"Detector image {height}×{width} exceeds input {input_height}×{input_width}")
        top, left = (input_height - height) // 2, (input_width - width) // 2
        tensor = torch.empty((1, 3, input_height, input_width), dtype=torch.float32)
        if (height, width) != imgsz:
            tensor.fill_(PAD_VALUE)
        tensor[0, :, top:top + height, left:left + width].copy_(
            torch.from_numpy(rgb).permute(2, 0, 1)
        )
        tensor.div_(255)

        options = self.options | {"imgsz": imgsz, "device": self.device}
        result = self.model.predict(tensor, **options)[0]
        assert result.orig_shape == imgsz
        boxes = result.boxes
        xyxy = boxes.xyxy.float().cpu().numpy()
        xyxy = xyxy - np.array([left, top, left, top], dtype=xyxy.dtype)
        return xyxy, boxes.conf.cpu().numpy(), boxes.cls.int().cpu().numpy()


class YoloSegmenter:
    """Convert YOLO crack instances into one score map per input ROI."""

    def __init__(self, weights: Path, device, roi_size: int = ROI_SIZE, options=None):
        from ultralytics import YOLO

        self.model, self.device = YOLO(str(weights)), _ultralytics_device(device)
        self.roi_size = roi_size
        self.options = SEGMENT_ARGS | (options or {})
        if self.model.task != "segment" or self.model.names[0] != "crack":
            raise ValueError(f"segmenter must be a segment model with class 0 = crack, got "
                             f"task={self.model.task} names={self.model.names}")

    def __call__(self, batch: np.ndarray):
        import torch

        tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255)   # RGB, [0, 1]
        maps = []
        options = self.options | {"imgsz": self.roi_size, "device": self.device}
        for result in self.model.predict(tensor, **options):
            if result.masks is None:
                maps.append(np.zeros((self.roi_size, self.roi_size), np.float32))
            else:   # union of crack instances on the crop canvas
                maps.append(result.masks.data.amax(dim=0).float().cpu().numpy())
        return maps


class CnnSegmenter:
    """Multi-teacher KD student from this repo (`pip install -e .`); returns sigmoid probabilities."""

    def __init__(self, weights: Path, resolved: Path, device):
        import torch

        from structural_defect_detection.config import ConfigLoader
        from structural_defect_detection.models import build_model

        self.torch = torch
        self.device = torch.device("cpu" if str(device) == "cpu" else f"cuda:{int(device)}")
        raw = yaml.safe_load(Path(resolved).read_text(encoding="utf-8"))
        settings = {key: raw[key] for key in ("data", "model")}
        # Three-class ROI checkpoints validate evaluation mode and PH loss weight.
        settings.update({key: raw[key] for key in ("evaluation", "loss") if key in raw})
        cfg = ConfigLoader.from_dict(settings)
        model = build_model(cfg.model, initialize=False)
        state = torch.load(weights, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        self.model = model.to(self.device).eval()
        self.mean = torch.tensor(cfg.data.mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.data.std, device=self.device).view(1, 3, 1, 1)

    def __call__(self, batch: np.ndarray):
        torch = self.torch
        rgb = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div(255).to(self.device)
        with torch.inference_mode():
            probabilities = self.model((rgb - self.mean) / self.std).sigmoid()[:, 0]
        return list(probabilities.float().cpu().numpy())


@dataclass
class Service:
    """Loaded models. Inference holds `lock` so one GPU model set serves requests one at a time."""

    detector_name: str
    detector: object
    segmenters: dict                       # key -> callable
    segmenter_names: dict                  # key -> display name
    errors: dict = field(default_factory=dict)   # what failed to load, by component
    lock: threading.Lock = field(default_factory=threading.Lock)
    enabled_presets: frozenset[str] = frozenset(PRESETS)

    def ready_presets(self) -> dict:
        ok = self.detector is not None
        return {name: ok and name in self.enabled_presets and preset.segmenter in self.segmenters
                for name, preset in PRESETS.items()}


def load_config(path: Path) -> dict:
    """Read the backend mapping and bind weight paths to the YAML directory."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    config["_base"] = Path(path).resolve().parent   # checkpoint paths are relative to the config
    return config


def load_service(config: dict) -> Service:
    """Load and warm the models used by enabled presets. A component that fails is recorded in
    `errors` so /health can say why, and presets needing it report not ready (HTTP 503)."""
    base, device = config["_base"], config.get("device", 0)
    geometry = InspectionGeometry.from_config(config)
    enabled_presets = frozenset(config.get("enabled_presets", PRESETS))
    unknown = enabled_presets - PRESETS.keys()
    if unknown:
        raise ValueError(f"Unknown enabled inspection presets: {', '.join(sorted(unknown))}")
    active = [PRESETS[name] for name in enabled_presets]
    needed_segmenters = {preset.segmenter for preset in active}

    def resolve(value):
        return (base / value).resolve()

    errors, segmenters, names = {}, {}, {}

    detector, det_cfg = None, config.get("detector", {})
    try:
        detector = YoloDetector(resolve(det_cfg["weights"]), device, det_cfg.get("options"))
        for hw in {preset.detector_hw for preset in active}:
            detector(np.zeros((*hw, 3), np.uint8), hw)            # warm-up per input size
    except Exception as error:  # noqa: BLE001 - reported through /health
        errors["detector"] = f"{type(error).__name__}: {error}"
        detector = None

    for key, seg_cfg in (config.get("segmenters") or {}).items():
        if key in {"cnn", "yolo"} and key not in needed_segmenters:
            continue
        try:
            if key == "yolo":
                segmenter = YoloSegmenter(resolve(seg_cfg["weights"]), device, geometry.roi_size, seg_cfg.get("options"))
            elif key == "cnn":
                segmenter = CnnSegmenter(resolve(seg_cfg["weights"]), resolve(seg_cfg["resolved"]), device)
            else:
                raise ValueError(f"unknown segmenter '{key}' (expected yolo or cnn)")
            segmenter(np.full((1, geometry.roi_size, geometry.roi_size, 3), PAD_VALUE, np.uint8))   # warm-up
            segmenters[key], names[key] = segmenter, seg_cfg.get("name", key)
        except Exception as error:  # noqa: BLE001
            errors[f"segmenter.{key}"] = f"{type(error).__name__}: {error}"

    return Service(det_cfg.get("name", "detector"), detector, segmenters, names, errors,
                   enabled_presets=enabled_presets)
