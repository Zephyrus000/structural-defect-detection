from pathlib import Path

import torch
from torch import nn

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.models import build_model


def test_roi_student_has_depthwise_spatial_convolutions_and_full_mask_gradients():
    config = (
        Path(__file__).resolve().parents[1] / "configs/experiments/cubit_cnn_depthwise_roi_kd.yaml"
    )
    student = build_model(ConfigLoader.load(config).model)

    for module in (student.encoder, student.decoder):
        spatial = [
            layer
            for layer in module.modules()
            if isinstance(layer, nn.Conv2d) and layer.kernel_size == (3, 3)
        ]
        assert spatial
        assert all(layer.groups == layer.in_channels == layer.out_channels for layer in spatial)

    logits = student(torch.randn(1, 3, 64, 64))
    assert logits.shape == (1, 1, 64, 64)
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in student.parameters())
