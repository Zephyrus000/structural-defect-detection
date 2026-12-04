"""Soft-target distillation for binary segmentation."""

import torch
from torch.nn import functional as F


def binary_distillation_loss(student_logits, teacher_logits, valid, temperature: float):
    if student_logits.shape != teacher_logits.shape or student_logits.shape != valid.shape:
        raise ValueError("Student logits, teacher logits and valid mask must have the same shape")
    soft_targets = (teacher_logits.detach().float() / temperature).sigmoid()
    pixel_loss = F.binary_cross_entropy_with_logits(
        student_logits.float() / temperature, soft_targets, reduction="none"
    )
    valid_pixels = valid.flatten(1).sum(1)
    per_sample = (pixel_loss * valid).flatten(1).sum(1) / valid_pixels.clamp_min(1)
    return per_sample.sum() / (valid_pixels > 0).sum().clamp_min(1) * temperature**2


def yolo_foreground_loss(student_logits, scores, target, valid, min_confidence: float):
    """Use instance confidence as a foreground soft target on agreed, valid pixels."""
    scores = scores.float() / 255
    selected = valid & target.bool() & (scores >= min_confidence)
    pixel_loss = F.binary_cross_entropy_with_logits(
        student_logits.float(), scores, reduction="none"
    )
    selected_per_sample = selected.flatten(1).sum(1)
    per_sample = (pixel_loss * selected).flatten(1).sum(1) / selected_per_sample.clamp_min(1)
    return per_sample.mean(), selected_per_sample.sum()


def roi_multi_teacher_loss(
    student_logits, teacher_logits, scores, target, valid, *, temperature, min_confidence
):
    """Distill reliable Hybrid pixels and YOLO foreground on the same annotated ROI."""
    if any(
        value.shape != student_logits.shape for value in (teacher_logits, scores, target, valid)
    ):
        raise ValueError("ROI distillation inputs must share the same pixel grid")
    student = student_logits.float()
    teacher = teacher_logits.detach().float()
    foreground = valid & target.bool()
    background = valid & ~target.bool()
    near_foreground = F.max_pool2d(foreground.float(), 7, stride=1, padding=3).bool()
    empty = ~foreground.flatten(2).any(2)[:, :, None, None]
    hard_background = background & (near_foreground | empty | (student.detach() >= 0))
    teacher_probability = teacher.sigmoid()
    reliable_foreground = foreground & (teacher_probability >= 0.6)
    reliable_background = hard_background & (teacher_probability <= 0.4)

    soft = (teacher / temperature).sigmoid()
    divergence = F.binary_cross_entropy_with_logits(student / temperature, soft, reduction="none")
    divergence = divergence - F.binary_cross_entropy_with_logits(
        teacher / temperature, soft, reduction="none"
    )
    regions = torch.stack((reliable_foreground.flatten(1), reliable_background.flatten(1)))
    size = regions.sum(-1)
    means = divergence.flatten(1).masked_fill(~regions, 0).sum(-1) / size.clamp_min(1)
    active = (size > 0).sum(0)
    balanced = (means.sum(0) / active.clamp_min(1)).sum() / (active > 0).sum().clamp_min(1)

    confidence = scores.detach().float() / 255
    agreed = foreground & (confidence >= min_confidence)
    selected = agreed.flatten(1).sum(1)
    weighted = (F.softplus(-student) * confidence).masked_fill(~agreed, 0).flatten(1).sum(1)
    yolo_loss = (weighted / selected.clamp_min(1)).sum() / (selected > 0).sum().clamp_min(1)
    return balanced * temperature**2, yolo_loss, selected.sum()
