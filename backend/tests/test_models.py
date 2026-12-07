"""Inspect warm-up coverage without requiring CUDA or checkpoint files."""

import pytest
from inspect_api import models


@pytest.mark.parametrize(("device", "expected"), [(0, [1, 2, 3]), ("cpu", [1])])
def test_warm_up_covers_configured_cuda_batch_sizes(monkeypatch, tmp_path, device, expected):
    batches = {"yolo": [], "cnn": []}

    def segmenter(name):
        def load(*_args):
            return lambda batch: batches[name].append(batch.shape[0])

        return load

    monkeypatch.setattr(models, "YoloDetector", lambda *_args: lambda *_: None)
    monkeypatch.setattr(models, "YoloSegmenter", segmenter("yolo"))
    monkeypatch.setattr(models, "CnnSegmenter", segmenter("cnn"))
    service = models.load_service({
        "_base": tmp_path, "device": device, "roi": {"size": 64, "batch": 3},
        "detector": {"weights": "det.pt"},
        "segmenters": {
            "yolo": {"weights": "seg.pt"}, "cnn": {"weights": "cnn.pt", "resolved": "cnn.yaml"},
        },
    })

    assert all(service.ready_presets().values())
    assert batches == {"yolo": expected, "cnn": expected}
