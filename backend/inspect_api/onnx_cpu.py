"""Run the Raspberry Pi ONNX models on dedicated Linux CPU cores."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from structural_defect_detection.roi import PAD_VALUE

from .models import Service
from .pipeline import CLASS_LABELS


@dataclass(frozen=True)
class CpuWorkers:
    """Processing and model workers with verified Linux scheduling masks."""

    processing: ThreadPoolExecutor
    detector: ThreadPoolExecutor
    cnn: ThreadPoolExecutor
    affinity: dict[str, list[int]]


def _pin(cores):
    os.sched_setaffinity(0, cores)
    if os.sched_getaffinity(0) != set(cores):
        raise RuntimeError(f"could not pin the worker to CPU cores {cores}")


@contextmanager
def cpu_workers(config):
    """Pin the calling threads for ONNX and the executor for all image work."""
    if not hasattr(os, "sched_setaffinity"):
        raise RuntimeError("cpu_affinity requires Linux")
    affinity = {"detector": [config["detector"]], "cnn": [config["cnn"]],
                "processing": config["processing"]}
    cores = affinity["detector"] + affinity["cnn"] + affinity["processing"]
    if (not affinity["processing"] or any(type(core) is not int for core in cores)
            or len(cores) != len(set(cores)) or not set(cores) <= os.sched_getaffinity(0)):
        raise ValueError("cpu_affinity must assign distinct available Linux CPU IDs")

    previous_threads = cv2.getNumThreads()
    try:
        with ExitStack() as stack:
            pools = {name: stack.enter_context(ThreadPoolExecutor(
                max_workers=1, initializer=_pin, initargs=(mask,), thread_name_prefix=f"inspection-{name}"
            )) for name, mask in affinity.items()}
            actual = {name: sorted(pool.submit(os.sched_getaffinity, 0).result())
                      for name, pool in pools.items()}
            pools["processing"].submit(cv2.setNumThreads, len(actual["processing"])).result()
            yield CpuWorkers(**pools, affinity=actual)
    finally:
        cv2.setNumThreads(previous_threads)


def _open_session(path: Path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class CpuOnnxModel:
    """Load and run a single-input, single-output session on one pinned worker."""

    def __init__(self, path, worker):
        self.worker = worker
        self.session = worker.submit(_open_session, path).result()
        (self.input,) = self.session.get_inputs()
        if self.input.type != "tensor(float)" or len(self.session.get_outputs()) != 1:
            raise ValueError(f"unexpected ONNX tensor contract in {path}")

    def __call__(self, tensor):
        return self.worker.submit(self.session.run, None, {self.input.name: tensor}).result()[0]


def _rgb_tensor(batch):
    tensor = np.ascontiguousarray(batch.transpose(0, 3, 1, 2), dtype=np.float32)
    tensor *= np.float32(1 / 255)
    return tensor


class OnnxDetector:
    """Letterbox RGB to the fixed YOLO input and return original-image boxes."""

    def __init__(self, model, input_hw, *, conf=0.25, iou=0.70, max_det=300):
        self.model, self.input_hw = model, input_hw
        self.conf, self.iou, self.max_det = conf, iou, max_det
        if model.input.shape != [1, 3, *input_hw]:
            raise ValueError(f"detector expects {model.input.shape}, configured input is {[1, 3, *input_hw]}")

    def __call__(self, rgb, imgsz):
        if imgsz != self.input_hw:
            raise ValueError(f"detector input must be {self.input_hw}")
        height, width = rgb.shape[:2]
        target_h, target_w = self.input_hw
        gain = min(target_h / height, target_w / width)
        resized_w, resized_h = max(1, round(width * gain)), max(1, round(height * gain))
        left, top = (target_w - resized_w) // 2, (target_h - resized_h) // 2
        canvas = np.full((target_h, target_w, 3), PAD_VALUE, dtype=np.uint8)
        canvas[top:top + resized_h, left:left + resized_w] = cv2.resize(
            rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR,
        )
        output = self.model(_rgb_tensor(canvas[None]))
        if output.ndim != 3 or output.shape[:2] != (1, 4 + len(CLASS_LABELS)):
            raise ValueError(f"invalid YOLO detector output shape {output.shape}")

        predictions = output[0].T
        scores = predictions[:, 4:].max(axis=1)
        classes = predictions[:, 4:].argmax(axis=1)
        selected = scores > self.conf
        xywh, scores, classes = predictions[selected, :4], scores[selected], classes[selected]
        xywh[:, :2] -= xywh[:, 2:] / 2
        keep = cv2.dnn.NMSBoxesBatched(xywh.tolist(), scores.tolist(), classes.tolist(), self.conf, self.iou)
        indices = np.asarray(keep, dtype=np.intp).reshape(-1)[:self.max_det]
        boxes = xywh[indices]
        boxes[:, 2:] += boxes[:, :2]
        boxes -= (left, top, left, top)
        boxes /= gain
        return boxes, scores[indices], classes[indices]


class OnnxCnnSegmenter:
    """Apply checkpoint normalization and recover one crack score map per ROI."""

    def __init__(self, model, resolved: Path, roi_size):
        self.model = model
        self.batch_size = model.input.shape[0]
        if model.input.shape[1:] != [3, roi_size, roi_size]:
            raise ValueError(f"segmenter input {model.input.shape} does not match ROI size {roi_size}")
        data = yaml.safe_load(resolved.read_text(encoding="utf-8"))["data"]
        self.mean = np.asarray(data["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.asarray(data["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or np.any(self.std <= 0):
            raise ValueError("CNN normalization must contain finite means and positive standard deviations")

    def __call__(self, batch):
        tensor = _rgb_tensor(batch)
        tensor -= self.mean
        tensor /= self.std
        logits = self.model(tensor)
        if logits.shape != (len(batch), 1, *batch.shape[1:3]):
            raise ValueError(f"invalid CNN segmenter output shape {logits.shape}")
        probabilities = logits[:, 0]
        np.clip(probabilities, -80, 80, out=probabilities)
        np.negative(probabilities, out=probabilities)
        np.exp(probabilities, out=probabilities)
        probabilities += 1
        return np.reciprocal(probabilities, out=probabilities)


def load_cpu_service(config, geometry, workers, input_hw):
    """Load and warm the ONNX models, recording failures for the health endpoint."""
    base = config["_base"]
    det_cfg, seg_cfg = config["detector"], config["segmenters"]["cnn"]
    service = Service(det_cfg.get("name", "detector"), None, {}, {})
    try:
        model = CpuOnnxModel(base / det_cfg["weights"], workers.detector)
        detector = OnnxDetector(model, input_hw, **det_cfg.get("options", {}))
        detector(np.full((*input_hw, 3), PAD_VALUE, dtype=np.uint8), input_hw)
        service.detector = detector
    except Exception as error:
        service.errors["detector"] = f"{type(error).__name__}: {error}"

    try:
        model = CpuOnnxModel(base / seg_cfg["weights"], workers.cnn)
        segmenter = OnnxCnnSegmenter(model, base / seg_cfg["resolved"], geometry.roi_size)
        if isinstance(segmenter.batch_size, int) and (segmenter.batch_size != 1 or geometry.roi_batch != 1):
            raise ValueError("a fixed-batch CNN requires a model and backend ROI batch size of 1")
        segmenter(np.full((1, geometry.roi_size, geometry.roi_size, 3), PAD_VALUE, dtype=np.uint8))
        service.segmenters["cnn"] = segmenter
        service.segmenter_names["cnn"] = seg_cfg.get("name", "cnn")
    except Exception as error:
        service.errors["segmenter.cnn"] = f"{type(error).__name__}: {error}"
    return service
