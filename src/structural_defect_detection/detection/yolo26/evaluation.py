"""One-to-one YOLO26 inference and original-coordinate COCO evaluation."""

import io
import platform
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader
from torchvision.ops import box_convert, box_iou

from ...utils import write_json
from .data import Letterbox, YoloData, image_files, letterbox, load_rgb

AP_MIN_CONFIDENCE = 0.001


def _decode(model: torch.nn.Module, images: torch.Tensor) -> torch.Tensor:
    predictions = model(images)
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    if (
        not isinstance(predictions, torch.Tensor)
        or predictions.ndim != 3
        or predictions.shape[0] != images.shape[0]
        or predictions.shape[-1] != 6
    ):
        raise ValueError("Expected YOLO26 one-to-one output shaped [batch, detections, 6]")
    predictions = predictions.float().cpu()
    if not torch.isfinite(predictions).all():
        raise FloatingPointError("Non-finite YOLO26 prediction")
    return predictions


def _original_predictions(
    predictions: torch.Tensor, transform: Letterbox, confidence: float
) -> torch.Tensor:
    predictions = predictions[predictions[:, 4] >= confidence]
    predictions[:, :4] = transform.to_original(predictions[:, :4])
    positive = (predictions[:, 2:4] > predictions[:, :2]).all(dim=1)
    return predictions[positive]


def _validate_thresholds(confidence: float, iou: float) -> None:
    if not 0 <= confidence <= 1 or not 0 < iou <= 1:
        raise ValueError("Expected confidence in [0, 1] and IoU in (0, 1]")


def _image_prediction(
    model: torch.nn.Module,
    path: Path,
    image_size: tuple[int, int],
    device: torch.device,
    confidence: float,
) -> dict:
    image, transform = letterbox(load_rgb(path), image_size)
    predictions = _decode(model, image.unsqueeze(0).to(device))[0]
    detections = _original_predictions(predictions, transform, confidence)
    return {
        "image": str(path),
        "shape": list(transform.original_shape),
        "boxes_xyxy": detections[:, :4].tolist(),
        "scores": detections[:, 4].tolist(),
        "labels": detections[:, 5].long().tolist(),
    }


def _prediction_paths(input_path: str | Path) -> tuple[Path, ...]:
    input_path = Path(input_path)
    paths = image_files(input_path) if input_path.is_dir() else (input_path,)
    if not paths:
        raise ValueError(f"No input images in {input_path}")
    return paths


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    input_path: str | Path,
    image_size: tuple[int, int],
    device: torch.device,
    *,
    confidence: float = 0.25,
) -> dict:
    _validate_thresholds(confidence, 0.5)
    paths = _prediction_paths(input_path)
    was_training = model.training
    model.eval()
    try:
        predictions = [
            _image_prediction(model, path, image_size, device, confidence) for path in paths
        ]
    finally:
        model.train(was_training)
    return {
        "images": predictions,
        "samples": len(predictions),
        "label_ids": "0-based",
        "confidence": confidence,
        "image_size": list(image_size),
    }


def _new_coco(images: list[dict], categories: list[dict], annotations: list[dict]) -> COCO:
    coco = COCO()
    coco.dataset = {"images": images, "categories": categories, "annotations": annotations}
    coco.createIndex()
    return coco


def _coco_metrics(
    images: list[dict],
    categories: list[dict],
    annotations: list[dict],
    predictions: list[dict],
) -> COCOeval:
    with redirect_stdout(io.StringIO()):
        truth = _new_coco(images, categories, annotations)
        results = truth.loadRes(predictions) if predictions else _new_coco(images, categories, [])
        evaluator = COCOeval(truth, results, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return evaluator


def _record_matches(
    predictions: torch.Tensor, target: dict, iou: float, counts: torch.Tensor
) -> None:
    truth = target["labels"]
    counts[:, 0] += truth.bincount(minlength=len(counts))
    boxes = target["boxes"]
    overlap = box_iou(predictions[:, :4], boxes)
    matched = torch.zeros(len(boxes), dtype=torch.bool)
    for i in predictions[:, 4].argsort(descending=True).tolist():
        cls = int(predictions[i, 5])
        localized = overlap[i] >= iou
        possible = localized & (truth == cls) & ~matched
        candidates = possible.nonzero().flatten()
        if candidates.numel():
            best = candidates[overlap[i, candidates].argmax()]
            matched[best] = True
            counts[cls, 1] += 1
        else:
            counts[cls, 2] += 1
            counts[cls, 3] += not localized.any().item()
            counts[cls, 4] += len(boxes) == 0


def _average(values: np.ndarray) -> float | None:
    valid = values[values >= 0]
    return float(valid.mean()) if valid.size else None


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    data: YoloData,
    device: torch.device,
    *,
    confidence: float = 0.25,
    iou: float = 0.5,
    output: str | Path | None = None,
) -> dict:
    """Compute COCO AP and class-aware operating-point counts on an unaugmented split."""
    _validate_thresholds(confidence, iou)
    dataset = loader.dataset
    if dataset.augment:
        raise ValueError("YOLO evaluation requires an unaugmented dataset")
    categories = [{"id": i, "name": name} for i, name in enumerate(data.names)]
    images, annotations, predictions = [], [], []
    # Columns are GT, TP, FP, FP with no overlapping GT, and FP on negative images.
    counts = torch.zeros((data.num_classes, 5), dtype=torch.long)

    was_training = model.training
    model.eval()
    try:
        for batch in loader:
            prediction_batch = _decode(model, batch["img"].to(device, non_blocking=True))
            for dense, target in zip(prediction_batch, batch["targets"], strict=True):
                image_id = target["image_id"]
                transform = target["transform"]
                height, width = transform.original_shape
                images.append(
                    {"id": image_id, "width": width, "height": height, "file_name": target["path"]}
                )
                for box, cls in zip(
                    box_convert(target["boxes"], "xyxy", "xywh").tolist(),
                    target["labels"].tolist(),
                    strict=True,
                ):
                    annotations.append(
                        {
                            "id": len(annotations) + 1,
                            "image_id": image_id,
                            "category_id": cls,
                            "bbox": box,
                            "area": box[2] * box[3],
                            "iscrowd": 0,
                        }
                    )
                detections = _original_predictions(
                    dense, transform, min(confidence, AP_MIN_CONFIDENCE)
                )
                classes = detections[:, 5].long()
                if not (
                    (classes >= 0) & (classes < data.num_classes) & (classes == detections[:, 5])
                ).all():
                    raise ValueError("YOLO26 predicted a class outside the dataset class map")
                _record_matches(detections[detections[:, 4] >= confidence], target, iou, counts)
                ap_candidates = detections[:, 4] >= AP_MIN_CONFIDENCE
                candidates = detections[ap_candidates]
                boxes = box_convert(candidates[:, :4], "xyxy", "xywh")
                for box, cls, score in zip(
                    boxes.tolist(),
                    classes[ap_candidates].tolist(),
                    candidates[:, 4].tolist(),
                    strict=True,
                ):
                    predictions.append(
                        {"image_id": image_id, "category_id": cls, "bbox": box, "score": score}
                    )
    finally:
        model.train(was_training)

    evaluator = _coco_metrics(images, categories, annotations, predictions)
    precision = evaluator.eval["precision"]
    per_class = {}
    for index, (name, (gt, tp, fp, background, negative)) in enumerate(
        zip(data.names, counts.tolist(), strict=True)
    ):
        per_class[name] = {
            "ap_50_95": _average(precision[:, :, index, 0, -1]),
            "ap_50": _average(precision[0, :, index, 0, -1]),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / gt if gt else None,
            "ground_truth": gt,
            "true_positives": tp,
            "false_positives": fp,
            "background_false_positives": background,
            "false_positives_on_negative_images": negative,
        }
    _, _, fp, background, negative = counts.sum(dim=0).tolist()
    split = "validation" if dataset.split == "val" else dataset.split
    report = {
        "task": "detection",
        "split": split,
        "samples": len(images),
        "image_size": list(dataset.image_size),
        "label_ids": "0-based",
        "map_50_95": _average(evaluator.stats[:1]),
        "map_50": _average(evaluator.stats[1:2]),
        "map_75": _average(evaluator.stats[2:3]),
        "per_class": per_class,
        "false_positives": fp,
        "background_false_positives": background,
        "false_positives_on_negative_images": negative,
        "false_positives_per_image": fp / len(images),
        "operating_point": {"confidence": confidence, "iou": iou},
        "ap_min_confidence": AP_MIN_CONFIDENCE,
        "policy": "COCO bbox AP@[.50:.95], maxDets=100, original image coordinates",
    }
    if output is not None:
        output = Path(output)
        write_json(output / f"{split}_metrics.json", report)
        write_json(output / f"{split}_predictions.json", predictions)
    return report


def _peak_process_rss_bytes() -> int | None:
    if platform.system() != "Linux":
        return None
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


@torch.inference_mode()
def benchmark(
    model: torch.nn.Module,
    input_path: str | Path,
    image_size: tuple[int, int],
    device: torch.device,
    *,
    confidence: float = 0.25,
    warmup: int = 5,
    repeats: int = 30,
) -> dict:
    """Measure batch-one latency from image file read to postprocessed output."""
    _validate_thresholds(confidence, 0.5)
    if warmup < 0 or repeats < 1:
        raise ValueError("Expected nonnegative warmup and positive repeats")
    device = torch.device(device)
    is_cuda = device.type == "cuda"
    paths = _prediction_paths(input_path)
    was_training = model.training
    model.eval()
    timings = []
    try:
        for index in range(warmup + repeats):
            if index == warmup and is_cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            _image_prediction(model, paths[index % len(paths)], image_size, device, confidence)
            if is_cuda:
                torch.cuda.synchronize(device)
            if index >= warmup:
                timings.append((time.perf_counter() - start) * 1000)
    finally:
        model.train(was_training)
    return {
        "latency_ms_p50": float(np.percentile(timings, 50)),
        "latency_ms_p95": float(np.percentile(timings, 95)),
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if is_cuda else None,
        "peak_process_rss_bytes": _peak_process_rss_bytes(),
        "batch_size": 1,
        "inputs": len(paths),
        "image_size": list(image_size),
        "confidence": confidence,
        "warmup": warmup,
        "repeats": repeats,
        "hardware": torch.cuda.get_device_name(device)
        if is_cuda
        else platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "threads": torch.get_num_threads(),
        "runtime": f"torch {torch.__version__}",
        "precision": str(next(model.parameters()).dtype),
        "pipeline_scope": "file read + letterbox + model + box scaling and filtering",
    }
