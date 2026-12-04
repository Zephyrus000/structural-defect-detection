"""Inference pipeline from handoff.md: decode -> detect -> crack ROIs -> letterbox -> segment -> stitch.

Everything here is model-agnostic: a detector and a segmenter are plain callables (see models.py),
so the geometry can be tested without checkpoints. All coordinates are pixels of the EXIF-corrected
original image, which is the only coordinate system of the API.
"""
from __future__ import annotations

import io
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageOps

ROI_SIZE = 512          # segmenter input, H = W
ROI_BATCH = 8           # max ROIs per segmenter call
PAD_VALUE = 114         # letterbox fill
CRACK = 0
CLASS_LABELS = {0: "crack", 1: "spalling", 2: "moisture"}

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# detector(rgb HxWx3 uint8, imgsz (h, w)) -> (xyxy float[N,4], confidence float[N], class_id int[N])
Detector = Callable[[np.ndarray, tuple], tuple]
# segmenter(batch Nx512x512x3 uint8 RGB) -> N maps 512x512 float (probability or 0/1 union mask)
Segmenter = Callable[[np.ndarray], Sequence[np.ndarray]]


@dataclass(frozen=True)
class Preset:
    name: str
    detector_hw: tuple
    segmenter: str          # key in the service's segmenters ("yolo" or "cnn")
    mask_threshold: float   # applied after resizing the ROI map back to the crop


PRESETS = {
    "demo_960_quality": Preset("demo_960_quality", (960, 960), "yolo", 0.50),
    "demo_960_fast": Preset("demo_960_fast", (960, 960), "cnn", 0.85),
    "demo_fhd_quality": Preset("demo_fhd_quality", (1088, 1920), "yolo", 0.50),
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
            image.load()
            rgb = ImageOps.exif_transpose(image).convert("RGB")
    except Image.DecompressionBombError:
        raise InputError(413, "image_too_large", "Ảnh có quá nhiều điểm ảnh") from None
    except Exception:  # truncated or corrupt file
        raise InputError(422, "invalid_image", "Không đọc được ảnh") from None
    return np.ascontiguousarray(np.asarray(rgb, dtype=np.uint8)), kind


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


def crop_bounds(bbox, width: int, height: int) -> tuple:
    """Step 3: padded crop around a crack box as ints (left, top, right, bottom), half-open."""
    x0, y0, x1, y1 = bbox
    dx, dy = max(16.0, 0.15 * (x1 - x0)), max(16.0, 0.15 * (y1 - y0))
    left, top = math.floor(x0 - dx), math.floor(y0 - dy)
    right, bottom = math.ceil(x1 + dx), math.ceil(y1 + dy)
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


@dataclass(frozen=True)
class Letterbox:
    pad_left: int
    pad_top: int
    resized_width: int
    resized_height: int


def letterbox(crop: np.ndarray, size: int = ROI_SIZE) -> tuple:
    """Step 4: fit a crop into a size x size canvas filled with 114, keeping the aspect ratio."""
    h, w = crop.shape[:2]
    gain = size / max(w, h)
    rw, rh = max(1, round(w * gain)), max(1, round(h * gain))
    resized = cv2.resize(crop, (rw, rh), interpolation=cv2.INTER_AREA if gain < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), PAD_VALUE, np.uint8)
    pad_left, pad_top = (size - rw) // 2, (size - rh) // 2
    canvas[pad_top:pad_top + rh, pad_left:pad_left + rw] = resized
    return canvas, Letterbox(pad_left, pad_top, rw, rh)


def restore(roi_map: np.ndarray, box: Letterbox, crop_width: int, crop_height: int) -> np.ndarray:
    """Step 6: drop the letterbox padding and resize an ROI map back to the crop size."""
    inner = np.asarray(roi_map, np.float32)[box.pad_top:box.pad_top + box.resized_height,
                                            box.pad_left:box.pad_left + box.resized_width]
    return cv2.resize(inner, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)


@dataclass
class Inspection:
    width: int
    height: int
    detections: list          # API detection dicts
    crack_mask: Optional[np.ndarray]   # bool HxW, None when no ROI has crack pixels
    timing_ms: dict


def inspect(rgb: np.ndarray, preset: Preset, detector: Detector, segmenter: Segmenter) -> Inspection:
    """Steps 2-7 on a decoded image. `rgb` is the EXIF-corrected original."""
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
        left, top, right, bottom = crop_bounds(det["bbox_xyxy"], width, height)
        det["crop_xyxy"] = [left, top, right, bottom]
        canvas, meta = letterbox(rgb[top:bottom, left:right])
        rois.append((index, (left, top, right, bottom), meta, canvas))

    mask = np.zeros((height, width), bool) if rois else None
    for start in range(0, len(rois), ROI_BATCH):          # step 5: batches of <= 8, order kept
        chunk = rois[start:start + ROI_BATCH]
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
    """The EXIF-corrected image the detector saw, as (bytes, media type)."""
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
