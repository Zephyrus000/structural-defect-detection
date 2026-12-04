from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from scripts.cache_yolo_teacher import cache_rois
from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data import DataModule
from structural_defect_detection.data.manifest import write_manifest
from structural_defect_detection.data.yolo_cache import score_path
from structural_defect_detection.experiments import ExperimentRunner
from structural_defect_detection.utils import file_hash


def test_three_class_roi_training_and_distillation(tmp_path):
    classes = ("crack", "spalling", "moisture")
    rng = np.random.default_rng(7)
    sources = []
    for channel, name in enumerate(classes):
        root = tmp_path / name
        root.mkdir()
        rows = []
        for split in ("train", "validation"):
            image = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
            mask = np.zeros((16, 16), dtype=np.uint8)
            mask[3:8, 4:9] = 255
            mask[0] = 128
            Image.fromarray(image).save(root / f"{split}.png")
            Image.fromarray(mask).save(root / f"{split}_mask.png")
            Image.fromarray((mask != 128).astype(np.uint8)).save(root / f"{split}_valid.png")
            rows.append(
                dict(
                    sample_id=f"{name}/{split}",
                    dataset_id=name,
                    release="fixture",
                    split=split,
                    image=f"{split}.png",
                    mask=f"{split}_mask.png",
                    valid_mask=f"{split}_valid.png",
                    annotation_coverage="masked",
                    width=16,
                    height=16,
                    source_image_id=f"{name}/{split}",
                )
            )
        write_manifest(root / "manifest.csv", rows)
        sources.append(
            dict(name=name, root=str(root), label_class=name, weight=3 if channel == 2 else 1)
        )

    value = {
        "data": {"sources": sources, "size": [16, 16], "train_mode": "resize", "augment": True},
        "model": {
            "classes": classes,
            "name": "hybrid",
            "channels": [4, 8],
            "feature_level": 1,
            "embed_dim": 8,
            "heads": 2,
            "window_size": 2,
            "decoder_channels": 4,
        },
        "training": {"epochs": 1, "effective_batch": 2},
        "loss": {"ph": {"weight": 0}, "cldice_weight": 0.05, "ecc_weight": 0.01},
        "evaluation": {"mode": "resize", "overlap": 0},
        "runtime": {"threads": 2},
        "output": {"root": str(tmp_path / "runs")},
    }
    teacher_cfg = ConfigLoader.from_dict(value)
    teacher = ExperimentRunner(teacher_cfg).run("teacher")
    validation = teacher["best_validation"]
    assert set(validation["classes"]) == set(classes)
    assert validation["selection"]["macro_dice"] == np.mean(
        [validation["classes"][name]["dice"] for name in classes]
    )
    assert teacher["history"][0]["training"]["samples"] == 5

    checkpoint = Path(teacher_cfg.output.root) / "teacher/checkpoints/best.pt"
    yolo = tmp_path / "yolo.pt"
    yolo.write_bytes(b"cache-test-checkpoint")
    cache = tmp_path / "cache"
    cache.mkdir()
    value["model"].update(name="cnn_only", cnn="depthwise")
    value["training"]["distillation"] = dict(
        teacher_checkpoint=str(checkpoint),
        yolo=dict(checkpoint=str(yolo), cache_dir=str(cache), min_confidence=0.35),
    )
    student_cfg = ConfigLoader.from_dict(value)
    masks = torch.zeros((3, 16, 16))
    masks[:, 3:8, 4:9] = 1
    # Supply predictions in a different order from the configured class order.
    predictions = SimpleNamespace(
        masks=SimpleNamespace(data=masks),
        boxes=SimpleNamespace(conf=torch.tensor([0.8, 0.6, 0.4]), cls=torch.tensor([2, 0, 1])),
    )
    model = SimpleNamespace(predict=lambda images, **_: [predictions for _ in images])
    cache_rois(student_cfg, model, cache, file_hash(yolo), "cpu", 2)
    data = DataModule(student_cfg)
    source, row = data.select("train")[0]
    with Image.open(cache / score_path(source, row)) as score:
        assert score.getpixel((4, 3)) == (153, 102, 204)
    for batch in data.train_loader(0):
        for valid, target, scores, metadata in zip(
            batch["valid"], batch["target"], batch["yolo_scores"], batch["metadata"], strict=True
        ):
            channel = classes.index(metadata["dataset_id"])
            assert valid.flatten(1).any(1).nonzero().flatten().tolist() == [channel]
            assert valid[channel].sum() == 240
            assert torch.equal(scores[channel] > 0, target[channel].bool())
    result = ExperimentRunner(student_cfg).run("student")
    assert result["history"][0]["training"]["yolo_supervised_pixels"] == 125
    assert result["history"][0]["training"]["yolo_distillation"] > 0
