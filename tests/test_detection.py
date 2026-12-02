"""Detection entry points, real CUBIT pixels, box alignment, COCO AP and KD gradients."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image

from structural_defect_detection.cli import main
from structural_defect_detection.detection.config import (
    DetectionConfig,
    DetectionKDConfig,
    load_config,
)
from structural_defect_detection.detection.data import DetectionDataset, prepare, read_boxes
from structural_defect_detection.detection.engine import train
from structural_defect_detection.detection.models import (
    build_detector,
    response_distillation,
    training_losses,
)


@pytest.fixture
def detection_config(tmp_path, annotated_crops):
    cfg = DetectionConfig()
    root = tmp_path / "dataset"
    root.mkdir()
    for i, (split, folder) in enumerate(
        (("train", "train2017"), ("val", "val2017"), ("test", "test2017"))
    ):
        image, target, valid, _, _ = annotated_crops[i % len(annotated_crops)]
        # Distinct real image crops keep the prepared split leakage check exercised.
        rgb = image[:64, i : 64 + i].copy()
        h, w = rgb.shape[:2]
        image_folder = root / "images" / folder
        label_folder = root / "labels" / folder
        image_folder.mkdir(parents=True)
        label_folder.mkdir(parents=True)
        Image.fromarray(rgb).save(image_folder / f"sample{i}.png")
        (label_folder / f"sample{i}.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        (root / f"{split}.txt").write_text(f"sample{i}\n")
    return replace(
        cfg,
        data=replace(cfg.data, root=str(root)),
        model=replace(
            cfg.model,
            name="fasterrcnn_mobilenet_v3_large_fpn",
            pretrained=False,
            min_size=64,
            max_size=64,
            detections_per_image=5,
        ),
        training=replace(cfg.training, epochs=1, effective_batch=1),
        runtime=replace(cfg.runtime, micro_batch=1, threads=2),
        output=replace(cfg.output, root=str(tmp_path / "runs")),
    )


def test_yolo_detection_box_contract(tmp_path):
    label = tmp_path / "labels.txt"
    label.write_text("2 0.5 0.5 1.0 1.0\n0 0.1 0.2 0 0.1\n")
    dropped = []
    assert read_boxes(label, 3, dropped) == [(3, [0, 0, 1, 1])]
    assert dropped[0]["line"] == 2
    for text in ("3 0.5 0.5 0.1 0.1", "0 nan 0.5 0.1 0.1", "0 0.1 0.1 0.8 0.8", "0 0.5 0.5 1"):
        label.write_text(text)
        with pytest.raises(ValueError):
            read_boxes(label, 3)


def test_detection_preparation_and_leakage(detection_config):
    cfg = detection_config
    report = prepare(cfg)
    assert report["ready"]
    ds = DetectionDataset(cfg, "train", epoch=3)
    image, target = ds[0]
    assert image.shape[0] == 3 and image.max() <= 1
    assert target["labels"].tolist() == [1]
    torch.testing.assert_close(target["boxes"], torch.tensor([[12.0, 12.0, 36.0, 36.0]]))
    assert torch.equal(target["boxes"], ds[0][1]["boxes"])
    source = Path(cfg.data.root) / "images/train2017/sample0.png"
    destination = Path(cfg.data.root) / "images/test2017/sample2.png"
    destination.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="overlap"):
        prepare(cfg)


def test_detection_kd_loss_has_student_only_gradient():
    kd = DetectionKDConfig(teacher_checkpoint="unused", score_threshold=0.1)
    student = torch.tensor([[0.0, 1.0, -1.0], [1.0, 0.0, -1.0]], requires_grad=True)
    teacher = torch.tensor([[-2.0, 4.0, 0.0], [4.0, -2.0, 0.0]], requires_grad=True)
    student_boxes = torch.zeros(2, 12, requires_grad=True)
    teacher_boxes = torch.ones(2, 12, requires_grad=True)
    loss = response_distillation(student, teacher, student_boxes, teacher_boxes, kd)
    loss.backward()
    assert loss > 0 and student.grad.abs().sum() > 0 and student_boxes.grad.abs().sum() > 0
    assert teacher.grad is None and teacher_boxes.grad is None


def test_detection_cli_train_resume_kd_and_evaluate(detection_config, tmp_path):
    cfg = detection_config
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg.to_dict()))
    assert main(["detect", "prepare", "--config", str(config)]) == 0
    assert main(["detect", "validate", "--config", str(config)]) == 0
    assert main(["detect", "train", "--config", str(config), "--run-id", "teacher"]) == 0
    run = Path(cfg.output.root) / "teacher"
    state = torch.load(run / "checkpoints/best.pt", weights_only=False, map_location="cpu")
    assert state["task"] == "detection" and state["step"] == 1
    assert (
        main(
            [
                "detect",
                "train",
                "--config",
                str(config),
                "--run-id",
                "teacher",
                "--resume",
                str(run / "checkpoints/last.pt"),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "detect",
                "evaluate",
                "--config",
                str(config),
                "--checkpoint",
                str(run / "checkpoints/best.pt"),
                "--split",
                "test",
                "--output",
                str(tmp_path / "test"),
            ]
        )
        == 0
    )
    metrics = json.loads((tmp_path / "test/test_metrics.json").read_text())
    assert metrics["samples"] == 1 and 0 <= metrics["metrics"]["map"] <= 1
    assert (
        main(
            [
                "detect",
                "predict",
                "--config",
                str(config),
                "--checkpoint",
                str(run / "checkpoints/best.pt"),
                "--input",
                str(Path(cfg.data.root) / "images/test2017"),
                "--output",
                str(tmp_path / "predictions"),
            ]
        )
        == 0
    )
    predictions = json.loads((tmp_path / "predictions/predictions.json").read_text())
    assert len(predictions["images"]) == 1
    kd = DetectionKDConfig(teacher_checkpoint=str(run / "checkpoints/best.pt"), score_threshold=0)
    student = replace(cfg, training=replace(cfg.training, distillation=kd))
    result = train(student, "student-kd", dry_run=True)
    assert result["optimizer_steps"] == 0 and result["losses"]["loss_distillation"] >= 0
    model = build_detector(cfg, initialize=False).eval()
    assert all(
        torch.isfinite(v).all() for v in model([DetectionDataset(cfg, "test")[0][0]])[0].values()
    )


def test_detection_configs_are_loadable():
    for path in Path("configs/detection").glob("*.yaml"):
        cfg = load_config(path, "configs/detection/machines/rtx3060.yaml")
        assert cfg.runtime.amp and cfg.runtime.micro_batch == 2


def test_detection_kd_between_resnet_and_mobilenet(detection_config):
    cfg = detection_config
    prepare(cfg)
    image, target = DetectionDataset(cfg, "train")[0]
    teacher_cfg = replace(cfg, model=replace(cfg.model, name="fasterrcnn_resnet50_fpn"))
    teacher = build_detector(teacher_cfg).eval().requires_grad_(False)
    student = build_detector(cfg).train()
    losses = training_losses(student, [image], [target], teacher, DetectionKDConfig("unused"))
    sum(losses.values()).backward()
    assert torch.isfinite(losses["loss_distillation"]) and losses["loss_distillation"] > 0
    assert all(p.grad is None for p in teacher.parameters())
    assert student.roi_heads.box_predictor.cls_score.weight.grad.abs().sum() > 0
