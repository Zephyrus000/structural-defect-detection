from types import SimpleNamespace

import numpy as np
import torch

from scripts.cache_yolo_teacher import predict_scores


def test_yolo_result_with_zero_retained_masks_adds_no_scores():
    mask = torch.zeros(1, 512, 512)
    mask[0, 10, 20] = 1
    results = [
        SimpleNamespace(
            masks=SimpleNamespace(data=torch.empty(0, 512, 512)),
            boxes=SimpleNamespace(conf=torch.empty(0)),
        ),
        SimpleNamespace(
            masks=SimpleNamespace(data=mask), boxes=SimpleNamespace(conf=torch.tensor([0.8])),
        ),
    ]
    model = SimpleNamespace(predict=lambda images, **kwargs: results)

    scores = predict_scores(model, np.zeros((512, 896, 3), dtype=np.uint8), "cpu", 2)

    assert scores.shape == (512, 896)
    assert scores[10, 404] == 204
    assert np.count_nonzero(scores) == 1
