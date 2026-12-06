"""Shared ROI geometry for dataset preparation, teacher evaluation, and serving."""

import math
from dataclasses import dataclass

DEFAULT_ROI_SIZE = 512
PAD_VALUE = 114


@dataclass(frozen=True)
class CropPolicy:
    """Expand detector boxes by a fraction, with a minimum pixel margin."""

    margin: float = 0.15
    minimum_margin: int = 16

    def bounds(self, bbox, width: int, height: int) -> tuple[int, int, int, int]:
        """Return clipped, half-open pixel coordinates in the original image."""
        x0, y0, x1, y1 = bbox
        dx = max(self.minimum_margin, self.margin * (x1 - x0))
        dy = max(self.minimum_margin, self.margin * (y1 - y0))
        return (
            max(0, math.floor(x0 - dx)), max(0, math.floor(y0 - dy)),
            min(width, math.ceil(x1 + dx)), min(height, math.ceil(y1 + dy)),
        )


@dataclass(frozen=True)
class Letterbox:
    """Locate the resized image content inside its padded square canvas."""

    pad_left: int
    pad_top: int
    resized_width: int
    resized_height: int

    @classmethod
    def fit(cls, width: int, height: int, size: int) -> "Letterbox":
        """Compute the resize and centered padding for an input of known dimensions."""
        gain = size / max(width, height)
        rw, rh = max(1, round(width * gain)), max(1, round(height * gain))
        return cls((size - rw) // 2, (size - rh) // 2, rw, rh)

    @property
    def content(self) -> tuple[slice, slice]:
        """Return the row and column slices for the unpadded content."""
        return (
            slice(self.pad_top, self.pad_top + self.resized_height),
            slice(self.pad_left, self.pad_left + self.resized_width),
        )


def letterbox(crop, size: int = DEFAULT_ROI_SIZE):
    """Resize an RGB crop without stretching, padding the square canvas with gray."""
    import cv2
    import numpy as np

    height, width = crop.shape[:2]
    box = Letterbox.fit(width, height, size)
    interpolation = cv2.INTER_AREA if max(width, height) > size else cv2.INTER_LINEAR
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[box.content] = cv2.resize(
        crop, (box.resized_width, box.resized_height), interpolation=interpolation
    )
    return canvas, box


def restore(roi_map, box: Letterbox, crop_width: int, crop_height: int):
    """Undo the padding and bilinearly resize scores to the original crop shape."""
    import cv2
    import numpy as np

    inner = np.asarray(roi_map, np.float32)[box.content]
    return cv2.resize(inner, (crop_width, crop_height), interpolation=cv2.INTER_LINEAR)
