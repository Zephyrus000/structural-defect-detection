import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # import inspect_api

from inspect_api.models import Service  # noqa: E402

# A crack drawn as a white diagonal line inside the crack box below.
CRACK_BOX = (100.0, 80.0, 220.0, 200.0)
SPALL_BOX = (300.0, 40.0, 380.0, 120.0)


def scene(width=400, height=300):
    rgb = np.full((height, width, 3), 90, np.uint8)
    for t in range(0, 101):
        x, y = 110 + t, 90 + t
        rgb[y - 1:y + 2, x - 1:x + 2] = 255
    return rgb


class FakeDetector:
    def __init__(self, boxes=(CRACK_BOX, SPALL_BOX), classes=(0, 1), scores=(0.87, 0.74)):
        self.boxes, self.classes, self.scores, self.calls = boxes, classes, scores, []

    def __call__(self, rgb, imgsz):
        self.calls.append((rgb.shape, imgsz))
        return np.array(self.boxes, float).reshape(-1, 4), np.array(self.scores, float), np.array(self.classes)


class BrightSegmenter:
    """'Segments' bright pixels of the letterboxed ROI, so masks follow the drawn line."""

    def __init__(self):
        self.batches = []

    def __call__(self, batch):
        self.batches.append(len(batch))
        return [(roi.mean(-1) > 200).astype(np.float32) for roi in batch]


class EmptySegmenter:
    def __call__(self, batch):
        return [np.zeros(batch.shape[1:3], np.float32) for _ in batch]


@pytest.fixture
def fake_service():
    return Service("fake-det", FakeDetector(), {"yolo": BrightSegmenter(), "cnn": EmptySegmenter()},
                   {"yolo": "fake-seg", "cnn": "fake-cnn"})
