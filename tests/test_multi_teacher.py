import json
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data import DataModule
from structural_defect_detection.data.yolo_cache import score_path
from structural_defect_detection.experiments import ExperimentRunner
from structural_defect_detection.losses.distillation import (
    roi_multi_teacher_loss,
    yolo_foreground_loss,
)
from structural_defect_detection.utils import file_hash


def test_yolo_loss_uses_only_confident_valid_label_agreement():
    student = torch.zeros((1, 1, 1, 4), requires_grad=True)
    scores = torch.tensor([[[[230, 235, 225, 20]]]], dtype=torch.uint8)
    target = torch.tensor([[[[1, 0, 1, 1]]]], dtype=torch.bool)
    valid = torch.tensor([[[[1, 1, 0, 1]]]], dtype=torch.bool)
    loss, pixels = yolo_foreground_loss(student, scores, target, valid, 0.7)
    assert pixels.item() == 1
    loss.backward()
    torch.testing.assert_close(
        student.grad, torch.tensor([[[[0.5 - 230 / 255, 0.0, 0.0, 0.0]]]])
    )


def test_roi_kd_filters_errors_and_uses_yolo_confidence_as_weight():
    student = torch.zeros((1, 1, 1, 6), requires_grad=True)
    hybrid = torch.tensor([[[[5., -5., -5., 5., 5., 5.]]]], requires_grad=True)
    target = torch.tensor([[[[1, 1, 0, 0, 1, 0]]]], dtype=torch.bool)
    scores = torch.tensor([[[[102, 180, 220, 0, 255, 0]]]], dtype=torch.uint8)
    valid = torch.tensor([[[[1, 1, 1, 1, 0, 1]]]], dtype=torch.bool)
    hybrid_loss, yolo_loss, pixels = roi_multi_teacher_loss(
        student, hybrid, scores, target, valid, temperature=2, min_confidence=.35
    )
    dh, = torch.autograd.grad(hybrid_loss, student, retain_graph=True)
    assert dh[0, 0, 0, 0] < 0 and dh[0, 0, 0, 2] > 0
    assert dh[0, 0, 0, [1, 3, 4, 5]].count_nonzero() == 0
    yolo_loss.backward()
    assert pixels.item() == 2
    assert student.grad[0, 0, 0, 0] < 0 and student.grad[0, 0, 0, 1] < 0
    assert student.grad[0, 0, 0, 2:].count_nonzero() == 0
    assert hybrid.grad is None


def test_multi_teacher_cache_aligns_and_is_training_only(real_config, tmp_path):
    raw = real_config.to_dict()
    raw["loss"]["ph"]["weight"] = 0
    raw["training"]["epochs"] = 1
    teacher_config = ConfigLoader.from_dict(raw)
    output = Path(teacher_config.output.root)
    ExperimentRunner(teacher_config).run("teacher")
    checkpoint = output / "teacher/checkpoints/best.pt"
    raw["model"]["name"] = "cnn_only"
    raw["data"].update(
        size=[16, 16], augment=True, foreground_crop_probability=1,
        resolution_augmentation={"probability": 1, "long_edges": [24]},
    )
    cache = tmp_path / "score-cache"
    raw["training"]["distillation"] = {
        "teacher_checkpoint": str(checkpoint),
        "yolo": {"cache_dir": str(cache), "checkpoint_sha256": "a" * 64},
    }
    cfg = ConfigLoader.from_dict(raw)
    data = DataModule(cfg)
    maps = {}
    scores = np.arange(24, dtype=np.uint8)[None, :] + np.arange(24, dtype=np.uint8)[:, None] + 190
    for source, row in data.select("train"):
        relative = score_path(source, row, 24)
        path = cache / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(scores).save(path)
        maps[relative] = {"source_image_id": row["source_image_id"], "sha256": file_hash(path)}
    manifest = cache / "index.json"
    manifest.write_text(json.dumps({
        "version": 1, "checkpoint_sha256": "a" * 64,
        "image_hashes": data.report["image_hashes_by_split"]["train"], "maps": maps,
    }))
    batch = next(iter(data.train_loader(0)))
    transform = batch["metadata"][0]["transform"]
    top, left, height, width = transform["crop"]
    expected = torch.from_numpy(scores[top : top + height, left : left + width].copy())[None]
    assert transform["resolution_long_edge"] == 24
    torch.testing.assert_close(batch["yolo_scores"][0], expected.flip(transform["flips"]))

    runner = ExperimentRunner(cfg)
    result = runner.run("student")
    log = result["history"][0]["training"]
    assert log["distillation"] == 0
    assert log["yolo_supervised_pixels"] > 0 and log["yolo_distillation"] > 0
    assert log["total"] == pytest.approx(log["dice"] + log["focal"] + 0.1 * log["yolo_distillation"])
    best = output / "student/checkpoints/best.pt"
    (cache / next(iter(maps))).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed after generation"):
        runner.run("student", resume=best.with_name("last.pt"))
    manifest.unlink()
    model, _, _ = runner.load_model(best)
    assert model(torch.zeros(1, 3, 16, 16)).shape == (1, 1, 16, 16)
