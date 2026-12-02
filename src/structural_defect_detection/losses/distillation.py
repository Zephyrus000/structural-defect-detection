"""Soft-target distillation for binary segmentation."""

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
