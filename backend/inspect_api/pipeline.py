"""Decode and resize images, detect defects, and stitch crack ROI predictions.

Everything here is model-agnostic: a detector and a segmenter are plain callables (see models.py),
so the geometry can be tested without checkpoints. Result coordinates and masks use the resized,
EXIF-corrected image without detector padding.
"""
from __future__ import annotations

import io
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

from structural_defect_detection.roi import (
    DEFAULT_ROI_SIZE as ROI_SIZE,
)
from structural_defect_detection.roi import (
    CropPolicy,
)
from structural_defect_detection.roi import (
    Letterbox as Letterbox,
)
from structural_defect_detection.roi import (
    letterbox as letterbox,
)
from structural_defect_detection.roi import (
    restore as restore,
)

ROI_BATCH = 8           # max ROIs per segmenter call
CRACK = 0
CLASS_LABELS = {0: "crack", 1: "spalling", 2: "moisture"}

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Detector boxes are relative to the input RGB image. imgsz is the padded tensor shape (h, w).
Detector = Callable[[np.ndarray, tuple], tuple]
# segmenter(batch Nx512x512x3 uint8 RGB) -> N maps 512x512 float (probability or 0/1 union mask)
Segmenter = Callable[[np.ndarray], Sequence[np.ndarray]]


@dataclass(frozen=True)
class Preset:
    name: str
    detector_hw: tuple[int, int]
    segmenter: str          # key in the service's segmenters ("yolo" or "cnn")
    mask_threshold: float   # applied after resizing the ROI map back to the crop
    content_hw: tuple[int, int] | None = None   # when smaller than the detector tensor


PRESETS = {
    "demo_960_quality": Preset("demo_960_quality", (960, 960), "yolo", 0.50),
    "demo_960_fast": Preset("demo_960_fast", (960, 960), "cnn", 0.85),
    "demo_fhd_quality": Preset("demo_fhd_quality", (1088, 1920), "yolo", 0.50, (1080, 1920)),
}
DEFAULT_PRESET = "demo_960_quality"


class InputError(Exception):
    """A request problem the API reports as {"error": {"code", "message"}} with `status`."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


def decode_image(data: bytes) -> tuple:
    """Step 1: decode once, apply EXIF orientation, return (rgb uint8 HxWx3, 'JPEG' | 'PNG')."""
    if data.startswith(JPEG_MAGIC):
        kind = "JPEG"
    elif data.startswith(PNG_MAGIC):
        kind = "PNG"
    else:
        raise InputError(415, "unsupported_media_type", "Chỉ nhận ảnh JPEG hoặc PNG")
    try:
        with Image.open(io.BytesIO(data)) as image:
            ImageOps.exif_transpose(image, in_place=True)
            rgb = np.array(image if image.mode == "RGB" else image.convert("RGB"), dtype=np.uint8)
    except Image.DecompressionBombError:
        raise InputError(413, "image_too_large", "Ảnh có quá nhiều điểm ảnh") from None
    except Exception:  # truncated or corrupt file
        raise InputError(422, "invalid_image", "Không đọc được ảnh") from None
    return rgb, kind


def resize_for_preset(rgb: np.ndarray, preset: Preset) -> np.ndarray:
    """Fit the visible image within the preset's bounds while retaining its aspect ratio."""
    height, width = rgb.shape[:2]
    max_height, max_width = preset.content_hw or preset.detector_hw
    scale = min(max_height / height, max_width / width)
    if scale >= 1:
        return rgb
    size = max(1, round(width * scale)), max(1, round(height * scale))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)


def clean_boxes(xyxy, confidence, class_id, width: int, height: int) -> list:
    """Step 2: clip boxes to the image and drop degenerate ones. Returns dicts in detector order."""
    boxes = []
    for (x0, y0, x1, y1), score, cls in zip(np.asarray(xyxy, float).reshape(-1, 4),
                                            np.asarray(confidence, float).reshape(-1),
                                            np.asarray(class_id).reshape(-1)):
        x0, x1 = min(max(x0, 0.0), width), min(max(x1, 0.0), width)
        y0, y1 = min(max(y0, 0.0), height), min(max(y1, 0.0), height)
        if x1 <= x0 or y1 <= y0:
            continue
        cls = int(cls)
        boxes.append({"class_id": cls, "label": CLASS_LABELS.get(cls, f"class_{cls}"),
                      "confidence": float(min(max(score, 0.0), 1.0)),
                      "bbox_xyxy": [float(x0), float(y0), float(x1), float(y1)]})
    return boxes


DEFAULT_CROP_POLICY = CropPolicy()


def crop_bounds(bbox, width: int, height: int) -> tuple:
    """Return a padded crack crop in original-image coordinates."""
    return DEFAULT_CROP_POLICY.bounds(bbox, width, height)


@dataclass(frozen=True)
class InspectionGeometry:
    """Configure ROI batch size, model input size, and detection box padding."""

    roi_size: int = ROI_SIZE
    roi_batch: int = ROI_BATCH
    crop: CropPolicy = DEFAULT_CROP_POLICY

    def __post_init__(self):
        if self.roi_size <= 0 or self.roi_batch <= 0:
            raise ValueError("ROI size and batch size must be positive")
        if self.crop.margin < 0 or self.crop.minimum_margin < 0:
            raise ValueError("ROI padding cannot be negative")

    @classmethod
    def from_config(cls, config: dict) -> "InspectionGeometry":
        """Read optional ROI settings from the backend configuration."""
        roi = config.get("roi", {})
        return cls(
            roi_size=roi.get("size", ROI_SIZE),
            roi_batch=roi.get("batch", ROI_BATCH),
            crop=CropPolicy(
                roi.get("margin", DEFAULT_CROP_POLICY.margin),
                roi.get("minimum_margin", DEFAULT_CROP_POLICY.minimum_margin),
            ),
        )


DEFAULT_GEOMETRY = InspectionGeometry()


@dataclass
class Inspection:
    width: int
    height: int
    detections: list          # API detection dicts
    crack_mask: Optional[np.ndarray]   # bool HxW, None when no ROI has crack pixels
    timing_ms: dict


def inspect(
    rgb: np.ndarray, preset: Preset, detector: Detector, segmenter: Segmenter,
    geometry: InspectionGeometry = DEFAULT_GEOMETRY,
) -> Inspection:
    """Detect, crop and stitch masks on the RGB image prepared for the selected preset."""
    height, width = rgb.shape[:2]
    started = time.perf_counter()
    raw = detector(rgb, preset.detector_hw)
    detections = clean_boxes(*raw, width, height)
    detected = time.perf_counter()

    rois = []   # (detection index, crop bounds, letterbox meta, canvas)
    for index, det in enumerate(detections):
        det["id"] = f"d{index}"
        det["crop_xyxy"], det["mask_status"] = None, "box_only"
        if det["class_id"] != CRACK:
            continue
        left, top, right, bottom = geometry.crop.bounds(det["bbox_xyxy"], width, height)
        det["crop_xyxy"] = [left, top, right, bottom]
        canvas, meta = letterbox(rgb[top:bottom, left:right], geometry.roi_size)
        rois.append((index, (left, top, right, bottom), meta, canvas))

    mask = np.zeros((height, width), bool) if rois else None
    for start in range(0, len(rois), geometry.roi_batch):
        chunk = rois[start:start + geometry.roi_batch]
        maps = segmenter(np.stack([canvas for *_, canvas in chunk]))
        if len(maps) != len(chunk):
            raise RuntimeError(f"segmenter returned {len(maps)} maps for {len(chunk)} ROIs")
        for (index, (left, top, right, bottom), meta, _), roi_map in zip(chunk, maps):
            roi_mask = restore(roi_map, meta, right - left, bottom - top) >= preset.mask_threshold
            detections[index]["mask_status"] = "available" if roi_mask.any() else "empty"
            mask[top:bottom, left:right] |= roi_mask                 # step 7: OR where ROIs overlap
    if mask is not None and not mask.any():
        mask = None
    finished = time.perf_counter()

    ordered = [{key: det[key] for key in ("id", "class_id", "label", "confidence", "bbox_xyxy",
                                          "crop_xyxy", "mask_status")} for det in detections]
    timing = {"detect": (detected - started) * 1000, "segment_and_stitch": (finished - detected) * 1000}
    return Inspection(width, height, ordered, mask, timing)


def encode_image(rgb: np.ndarray, kind: str) -> tuple:
    """Encode the visible inspection image as (bytes, media type)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if kind == "JPEG":
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        media = "image/jpeg"
    else:
        ok, buf = cv2.imencode(".png", bgr)
        media = "image/png"
    if not ok:
        raise RuntimeError("could not encode the result image")
    return buf.tobytes(), media


def encode_mask(mask: np.ndarray) -> bytes:
    """8-bit grayscale PNG: 0 background, 255 crack."""
    ok, buf = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise RuntimeError("could not encode the crack mask")
    return buf.tobytes()
