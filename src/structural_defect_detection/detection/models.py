"""Torchvision Faster R-CNN detectors and response distillation on shared proposals."""

import torch
from torch.nn import functional as F
from torchvision.models import detection, get_model_weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import FrozenBatchNorm2d


def build_detector(cfg, initialize=True):
    factory = getattr(detection, cfg.model.name)
    model = factory(
        weights=None,
        weights_backbone=None,
        min_size=cfg.model.min_size,
        max_size=cfg.model.max_size,
        box_detections_per_img=cfg.model.detections_per_image,
        box_score_thresh=0.001,
    )
    # Keep normalization and trainable parameters identical for initialization, resume and teacher.
    epsilon = 0.0 if cfg.model.name == "fasterrcnn_resnet50_fpn" else 1e-5
    for name, module in list(model.named_modules()):
        if isinstance(module, torch.nn.BatchNorm2d):
            model.set_submodule(name, FrozenBatchNorm2d(module.num_features, eps=epsilon))
    if initialize and cfg.model.pretrained:
        weights = get_model_weights(cfg.model.name).DEFAULT
        state = weights.get_state_dict(
            progress=True, check_hash=True, model_dir=".cache/detection_weights"
        )
        model.load_state_dict(state, strict=True)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, len(cfg.data.classes) + 1
    )
    return model


def response_distillation(student_logits, teacher_logits, student_boxes, teacher_boxes, kd):
    student_logits, teacher_logits = student_logits.float(), teacher_logits.detach().float()
    if student_logits.shape != teacher_logits.shape or student_boxes.shape != teacher_boxes.shape:
        raise ValueError("Detection teacher and student must share the class mapping")
    if not len(student_logits):
        return student_logits.sum() * 0
    temperature = kd.temperature
    classification = (
        F.kl_div(
            (student_logits / temperature).log_softmax(-1),
            (teacher_logits / temperature).softmax(-1),
            reduction="batchmean",
        )
        * temperature**2
    )
    probability = teacher_logits.softmax(-1)
    confidence, label = probability.max(-1)
    foreground = (label > 0) & (confidence >= kd.score_threshold)
    indices = torch.arange(len(label), device=label.device)[foreground]
    student_boxes = student_boxes.float().reshape(len(label), -1, 4)
    teacher_boxes = teacher_boxes.detach().float().reshape(len(label), -1, 4)
    if indices.numel():
        regression = F.smooth_l1_loss(
            student_boxes[indices, label[foreground]],
            teacher_boxes[indices, label[foreground]],
            beta=1 / 9,
        )
    else:
        regression = student_boxes.sum() * 0
    return classification + kd.box_weight * regression


def training_losses(model, images, targets, teacher=None, kd=None):
    if teacher is None:
        return model(images, targets)
    # Both backbones see the student's normalized images and identical resized box coordinates.
    transformed, targets = model.transform(images, targets)
    features = model.backbone(transformed.tensors)
    proposals, losses = model.rpn(transformed, features, targets)
    _, roi_losses = model.roi_heads(features, proposals, transformed.image_sizes, targets)
    losses.update(roi_losses)
    shared = [
        torch.cat([t["boxes"], p], dim=0)[: kd.max_proposals].detach()
        for t, p in zip(targets, proposals, strict=True)
    ]
    pooled = model.roi_heads.box_roi_pool(features, shared, transformed.image_sizes)
    logits, boxes = model.roi_heads.box_predictor(model.roi_heads.box_head(pooled))
    with torch.no_grad():
        teacher_features = teacher.backbone(transformed.tensors)
        teacher_pooled = teacher.roi_heads.box_roi_pool(
            teacher_features, shared, transformed.image_sizes
        )
        teacher_logits, teacher_boxes = teacher.roi_heads.box_predictor(
            teacher.roi_heads.box_head(teacher_pooled)
        )
    losses["loss_distillation"] = kd.weight * response_distillation(
        logits, teacher_logits, boxes, teacher_boxes, kd
    )
    return losses
