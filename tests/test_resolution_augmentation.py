import numpy as np
import pytest
import torch

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data.dataset import SegmentationDataset, downsample_patch
from structural_defect_detection.engine import Trainer
from structural_defect_detection.experiments import ExperimentRunner


def test_downsampling_keeps_aligned_labels_and_ignores_uncertain_pixels():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    target = np.zeros((32, 32), dtype=bool)
    valid = np.ones_like(target)
    image[0:4, 0:4] = 240
    target[0:4, 0:4] = True
    target[0, 4] = True
    valid[0, 8] = False
    observed, crack, visible = downsample_patch(image, target, valid, (8, 8), 0.2)
    np.testing.assert_equal(observed[0, 0], [240, 240, 240])
    np.testing.assert_equal(crack[0, :4], [True, False, False, False])
    np.testing.assert_equal(visible[0, :4], [True, False, False, True])


def test_resolution_augmentation_is_repeatable_and_training_only():
    config = ConfigLoader.from_dict({
        "data": {
            "size": [8, 8],
            "resolution_augmentation": {"probability": 1.0, "scale_range": [0.25, 0.25]},
        },
        "evaluation": {"overlap": 2},
    })
    original = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    target = np.zeros((32, 32), dtype=bool)
    valid = np.ones_like(target)
    source = config.data.sources[0]
    dataset = SegmentationDataset([], config, epoch=2)

    def transform(split):
        return dataset.transform(
            original, target, valid, source, {"sample_id": "example", "split": split},
        )

    train = transform("train")
    repeat = transform("train")
    val = transform("validation")
    assert train["metadata"]["transform"]["crop"] == [0, 0, 32, 32]
    assert train["metadata"]["transform"]["resolution_scale"] == 0.25
    assert val["metadata"]["transform"]["crop"][2:] == [8, 8]
    assert "resolution_scale" not in val["metadata"]["transform"]
    assert train["image"].shape == val["image"].shape == (3, 8, 8)
    torch.testing.assert_close(train["image"], repeat["image"], rtol=0, atol=0)
    assert not torch.equal(train["image"], val["image"])


def test_degraded_batches_train_from_labels_without_teacher(real_config, tmp_path, monkeypatch):
    settings = real_config.to_dict()
    settings["data"].update(
        size=[24, 24], augment=True,
        resolution_augmentation={"probability": 1.0, "scale_range": [0.5, 0.5]},
    )
    settings["loss"]["ph"]["weight"] = 0
    settings["training"].update(epochs=1)
    ExperimentRunner(ConfigLoader.from_dict(settings)).run("teacher")
    checkpoint = tmp_path / "runs/teacher/checkpoints/best.pt"
    settings["training"]["distillation"] = {"teacher_checkpoint": str(checkpoint)}
    settings["model"]["name"] = "cnn_only"
    original = Trainer._train_epoch

    def check(self, epoch):
        def unexpected_teacher_forward(*_):
            pytest.fail("Teacher received a low-resolution sample")

        with monkeypatch.context() as patch:
            patch.setattr(self.teacher, "forward", unexpected_teacher_forward)
            return original(self, epoch)

    monkeypatch.setattr(Trainer, "_train_epoch", check)
    result = ExperimentRunner(ConfigLoader.from_dict(settings)).run("student")
    metrics = result["history"][0]["training"]
    assert metrics["samples"] == 2 and metrics["distillation"] == 0
    assert metrics["total"] == pytest.approx(metrics["dice"] + metrics["focal"])
