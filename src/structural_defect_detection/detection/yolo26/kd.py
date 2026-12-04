"""Feature and cross-head distillation for the YOLO26 detection head."""

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import dist2bbox, make_anchors

Predictions = dict[str, Any]
HeadFeatures = tuple[list[Tensor], list[Tensor]]


@dataclass(frozen=True)
class KDSchedule:
    """Ramp each KD loss independently; the first training epoch is epoch zero."""

    feature_start: int
    feature_ramp: int
    feature_weight: float
    cross_start: int
    cross_ramp: int
    cross_weight: float

    def __post_init__(self) -> None:
        epochs = (self.feature_start, self.feature_ramp, self.cross_start, self.cross_ramp)
        if any(type(epoch) is not int or epoch < 0 for epoch in epochs):
            raise ValueError("KD starts and ramps must be nonnegative integer epoch counts")
        if any(
            not math.isfinite(weight) or weight < 0
            for weight in (self.feature_weight, self.cross_weight)
        ):
            raise ValueError("KD weights must be finite and nonnegative")
        if self.feature_weight and self.cross_weight and self.cross_start <= self.feature_start:
            raise ValueError("CrossKD must start after feature distillation")

    def weights(self, epoch: int) -> tuple[float, float]:
        feature = self.feature_weight * _ramp(epoch, self.feature_start, self.feature_ramp)
        cross = self.cross_weight * _ramp(epoch, self.cross_start, self.cross_ramp)
        return feature, cross


def _ramp(epoch: int, start: int, duration: int) -> float:
    return min(max((epoch - start + 1) / max(duration, 1), 0.0), 1.0)


def detection_loss(
    model: DetectionModel,
    predictions: Predictions | tuple[Tensor, Predictions],
    batch: dict[str, Tensor],
    *,
    need_foreground: bool = False,
) -> tuple[Tensor, dict[str, Tensor], Tensor | None]:
    """Use the native dual-head objective and return its one-to-many assignment when requested."""
    if not need_foreground:
        loss, items = model.loss(batch, predictions)
        return loss, items, None

    if getattr(model, "criterion", None) is None:
        model.criterion = model.init_criterion()
    criterion = model.criterion
    raw = criterion.one2many.parse_output(predictions)
    one2many = raw["one2many"]
    assigned, many_loss, _ = criterion.one2many.get_assigned_targets_and_loss(one2many, batch)
    one_loss, items = criterion.one2one.loss(raw["one2one"], batch)
    # Match the pinned Ultralytics E2ELoss weighting and batch-size scaling.
    loss = many_loss * one2many["boxes"].shape[0] * criterion.o2m + one_loss * criterion.o2o
    return loss, items, assigned[0].bool()


def _convolutions(block: nn.Module) -> list[nn.Conv2d]:
    return [module for module in block.modules() if isinstance(module, nn.Conv2d)]


def _cross_logits(towers: nn.ModuleList, adapters: nn.ModuleList, features: list[Tensor]) -> Tensor:
    outputs = []
    for tower, adapter, feature in zip(towers, adapters, features, strict=True):
        value = adapter(feature.float())
        # The student ran the first stage. The corresponding frozen teacher tail stays in autograd.
        for stage in list(tower.children())[1:]:
            value = stage(value)
        outputs.append(value.flatten(2))
    return torch.cat(outputs, dim=2)


def _box_loss(boxes: Tensor, targets: Tensor, foreground: Tensor) -> Tensor:
    valid = foreground & (targets[..., 2:] > targets[..., :2]).all(dim=-1)
    valid &= (boxes[..., 2:] > boxes[..., :2]).all(dim=-1)
    giou = bbox_iou(boxes[valid], targets[valid], xywh=False, GIoU=True)
    # An empty selection leaves a differentiable zero in the box tower's graph.
    return (1 - giou).sum() / valid.sum().clamp_min(1)


class Distillation(nn.Module):
    """Trainable adapters and the two KD losses. Only adapters are saved in this module's state."""

    def __init__(
        self, student: DetectionModel, teacher: DetectionModel, box_weight: float = 1.0
    ) -> None:
        super().__init__()
        if not math.isfinite(box_weight) or box_weight < 0:
            raise ValueError("CrossKD box weight must be finite and nonnegative")
        student_head, teacher_head = student.model[-1], teacher.model[-1]
        if (
            not student_head.end2end
            or not teacher_head.end2end
            or student_head.reg_max != 1
            or teacher_head.reg_max != 1
            or student_head.nc != teacher_head.nc
            or student_head.stride.tolist() != teacher_head.stride.tolist()
            or student_head.cv2 is None
            or teacher_head.cv2 is None
        ):
            raise ValueError(
                "KD requires unfused YOLO26 heads with matching strides and classes and reg_max=1"
            )

        # Keep both models out of adapter parameters/state; their lifecycles belong to the trainer.
        self._models = (student, teacher.float().eval().requires_grad_(False))
        self.box_weight = box_weight
        self.feature_adapters = nn.ModuleList(
            nn.Conv2d(_convolutions(src[0])[0].in_channels, _convolutions(dst[0])[0].in_channels, 1)
            for src, dst in zip(student_head.cv2, teacher_head.cv2, strict=True)
        )
        self.box_adapters = self._head_adapters(student_head.cv2, teacher_head.cv2)
        self.class_adapters = self._head_adapters(student_head.cv3, teacher_head.cv3)

    @staticmethod
    def _head_adapters(student: nn.ModuleList, teacher: nn.ModuleList) -> nn.ModuleList:
        return nn.ModuleList(
            nn.Conv2d(
                _convolutions(src[0])[-1].out_channels, _convolutions(dst[0])[-1].out_channels, 1
            )
            for src, dst in zip(student, teacher, strict=True)
        )

    def predict_student(
        self, images: Tensor, *, capture_cross: bool
    ) -> tuple[Predictions, HeadFeatures | None]:
        """Capture the first stage outputs in the same pass as native supervision."""
        student, _ = self._models
        if not capture_cross:
            return student(images), None

        student_head = student.model[-1]
        captured: HeadFeatures = ([], [])
        handles = []
        try:
            for towers, outputs in zip((student_head.cv2, student_head.cv3), captured, strict=True):
                for tower in towers:
                    # Bind each feature list to its own hook while avoiding a second BN update.
                    def capture(_module, _args, output, destination=outputs):
                        destination.append(output)

                    handles.append(tower[0].register_forward_hook(capture))
            predictions = student(images)
        finally:
            for handle in handles:
                handle.remove()
        return predictions, captured

    def forward(
        self,
        images: Tensor,
        student_predictions: Predictions,
        foreground_mask: Tensor | None,
        *,
        feature_weight: float,
        cross_weight: float,
        cross_features: HeadFeatures | None = None,
    ) -> dict[str, Tensor]:
        """Compare teacher targets and student neck/head representations in FP32."""
        student_raw = student_predictions["one2many"]
        feature = classification = box = student_raw["scores"].new_zeros((), dtype=torch.float32)
        if not feature_weight and not cross_weight:
            return {
                "feature": feature,
                "classification": classification,
                "box": box,
                "total": feature,
            }

        _, teacher = self._models
        teacher_head = teacher.model[-1]
        with torch.autocast(device_type=images.device.type, enabled=False):
            with torch.no_grad():
                _, teacher_predictions = teacher(images.float())
                teacher_raw = teacher_predictions["one2many"]

            student_neck, teacher_neck = student_raw["feats"], teacher_raw["feats"]
            if [x.shape[-2:] for x in student_neck] != [x.shape[-2:] for x in teacher_neck]:
                raise ValueError("Teacher and student must share the same P3, P4, and P5 grids")

            if feature_weight:
                feature = torch.stack(
                    [
                        F.mse_loss(
                            F.normalize(adapter(src.float()), dim=1), F.normalize(dst, dim=1)
                        )
                        for adapter, src, dst in zip(
                            self.feature_adapters, student_neck, teacher_neck, strict=True
                        )
                    ]
                ).mean()

            if cross_weight:
                if cross_features is None or foreground_mask is None:
                    raise ValueError(
                        "CrossKD requires the captured student tower features and native foreground mask"
                    )
                box_features, class_features = cross_features
                scores = _cross_logits(teacher_head.cv3, self.class_adapters, class_features)
                classification = F.binary_cross_entropy_with_logits(
                    scores, teacher_raw["scores"].sigmoid()
                )
                distances = _cross_logits(teacher_head.cv2, self.box_adapters, box_features)
                anchors, strides = make_anchors(teacher_neck, teacher_head.stride, 0.5)
                boxes = dist2bbox(distances.transpose(1, 2), anchors, xywh=False) * strides
                targets = (
                    dist2bbox(teacher_raw["boxes"].transpose(1, 2), anchors, xywh=False) * strides
                )
                box = _box_loss(boxes, targets, foreground_mask)

        total = feature_weight * feature + cross_weight * (classification + self.box_weight * box)
        return {"feature": feature, "classification": classification, "box": box, "total": total}
