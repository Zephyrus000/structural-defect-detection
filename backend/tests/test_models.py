from types import SimpleNamespace

import numpy as np
import pytest
from inspect_api.models import YoloDetector


def test_yolo_detector_pads_normalizes_and_remaps_tensor_boxes():
    torch = pytest.importorskip("torch")
    rgb = np.full((58, 80, 3), (51, 102, 153), dtype=np.uint8)
    boxes = SimpleNamespace(
        xyxy=torch.tensor([[10.0, 4.0, 30.0, 14.0]]),
        conf=torch.tensor([0.9]),
        cls=torch.tensor([0.0]),
    )

    def predict(tensor, **options):
        assert options["imgsz"] == (64, 96)
        assert tensor.shape == (1, 3, 64, 96) and tensor.dtype == torch.float32
        assert tensor[0, :, 3, 8].tolist() == pytest.approx([0.2, 0.4, 0.6])
        assert tensor[0, :, 2, 8].tolist() == pytest.approx([114 / 255] * 3)
        assert tensor[0, :, 3, 7].tolist() == pytest.approx([114 / 255] * 3)
        return [SimpleNamespace(orig_shape=(64, 96), boxes=boxes)]

    detector = YoloDetector.__new__(YoloDetector)
    detector.model = SimpleNamespace(predict=predict)
    detector.device = "cpu"
    detector.options = {}
    xyxy, confidence, class_ids = detector(rgb, (64, 96))
    assert xyxy.tolist() == [[2.0, 1.0, 22.0, 11.0]]
    assert confidence.tolist() == pytest.approx([0.9])
    assert class_ids.tolist() == [0]
