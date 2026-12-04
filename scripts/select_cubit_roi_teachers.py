"""Select each ROI teacher on original-frame validation Dice and write the KD config."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from filelock import FileLock
from train_cubit_roi_seg import DETECTOR_CONF, DETECTOR_SIZE, SIZE, SOURCE, predicted_crops
from ultralytics import YOLO

from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.data.manifest import load_arrays, read_manifest
from structural_defect_detection.models import build_model
from structural_defect_detection.utils import file_hash, write_json

JOB = Path(".cache/cubit_seg_roi_512")
YOLO_RUN = JOB / "runs/yolo11n_seg_cubit_roi_512_e100"
HYBRID_RUN = JOB / "runs/hybrid_roi_efficient_512_e100"
REPORT = JOB / "teacher_roi_selection.json"
CONFIG = JOB / "selected_multi_teacher_roi.yaml"
BASE_CONFIG = Path("configs/experiments/cubit_cnn_depthwise_roi_multi_teacher_kd.yaml")
YOLO_CONF = 0.25
MASK_THRESHOLD = 0.50
BATCH = 8


def get_checkpoints():
    with (YOLO_RUN / "results.csv").open(newline="", encoding="utf-8") as handle:
        yolo_history = list(csv.DictReader(handle))
    hybrid_state = json.loads((HYBRID_RUN / "state.json").read_text(encoding="utf-8"))
    hybrid_history = json.loads((HYBRID_RUN / "history.json").read_text(encoding="utf-8"))
    if not yolo_history or int(yolo_history[-1]["epoch"]) != 100:
        raise RuntimeError("YOLO11n-seg must complete 100 epochs before selection")
    if hybrid_state["status"] != "completed" or len(hybrid_history) != 100:
        raise RuntimeError("Hybrid must complete 100 epochs before selection")
    return {
        "yolo": [YOLO_RUN / "weights" / name for name in ("best.pt", "last.pt")],
        "hybrid": [HYBRID_RUN / "checkpoints" / name for name in ("best.pt", "last.pt")],
    }


def load_segmenter(family, path, device):
    if family == "yolo":
        model = YOLO(str(path))
        if model.task != "segment" or model.names != {0: "crack"}:
            raise ValueError(f"Expected a crack segmentation model: {path}")

        def predict(batch):
            results = model.predict(
                batch,
                imgsz=SIZE,
                conf=YOLO_CONF,
                classes=[0],
                retina_masks=True,
                device=device,
                quantize=32,
                verbose=False,
            )
            return [
                result.masks.data.amax(0).float().cpu().numpy()
                if result.masks is not None
                else np.zeros((SIZE, SIZE), dtype=np.float32)
                for result in results
            ]

        return predict
    state = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ConfigLoader.from_dict({key: state["config"][key] for key in ("data", "model")})
    model = build_model(cfg.model, initialize=False)
    model.load_state_dict(state["model"], strict=True)
    model.to(device).eval()
    mean = torch.tensor(cfg.data.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg.data.std, device=device).view(1, 3, 1, 1)

    def predict(batch):
        return model((batch - mean) / std).sigmoid().float().cpu().numpy()[:, 0]

    return predict


def prepare_rois(image, boxes, device):
    images, geometry = [], []
    for x0, y0, x1, y1 in boxes:
        crop = image[y0:y1, x0:x1]
        h, w = crop.shape[:2]
        scale = SIZE / max(h, w)
        h, w = max(1, round(h * scale)), max(1, round(w * scale))
        top, left = (SIZE - h) // 2, (SIZE - w) // 2
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        canvas[top : top + h, left : left + w] = cv2.resize(crop, (w, h), interpolation=interp)
        images.append(canvas)
        geometry.append((top, left, h, w))
    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device).float().div_(255)
    return tensor, geometry


@torch.inference_mode()
def score_frame(detector, segmenters, sample, device):
    image, target, valid = sample
    boxes = [bounds for bounds, _ in predicted_crops(detector, image, mining=False)]
    if boxes:
        crops, geometry = prepare_rois(image, boxes, device)
    valid = np.asarray(valid, dtype=np.uint8)
    truth = np.asarray(target & valid.astype(bool), dtype=np.uint8)
    positives = cv2.countNonZero(truth)
    scores = {}
    for name, segment in segmenters.items():
        mask = np.zeros_like(truth)
        if boxes:
            maps = [score for batch in crops.split(BATCH) for score in segment(batch)]
            for score, bounds, transform in zip(maps, boxes, geometry, strict=True):
                if score.shape != (SIZE, SIZE) or not np.isfinite(score).all():
                    raise ValueError(f"Invalid mask predicted by {name}")
                x0, y0, x1, y1 = bounds
                top, left, h, w = transform
                content = score[top : top + h, left : left + w]
                restored = cv2.resize(content, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
                mask[y0:y1, x0:x1] |= restored >= MASK_THRESHOLD
        mask &= valid
        predicted = cv2.countNonZero(mask)
        tp = cv2.countNonZero(cv2.bitwise_and(mask, truth))
        scores[name] = (
            2 * tp / (positives + predicted) if positives + predicted else 1.0,
            tp / positives if positives else 1.0,
            tp / predicted if predicted else 0.0,
        )
    return scores


def select_teachers(checkpoints, detector_path, rows, device="cuda:0"):
    detector = YOLO(str(detector_path))
    if detector.task != "detect" or detector.names.get(0) != "crack":
        raise ValueError(f"Expected a detector with crack at class ID 0: {detector_path}")
    segmenters, candidates = {}, {}
    for family, paths in checkpoints.items():
        seen = set()
        for path in paths:
            digest = file_hash(path)
            if digest in seen:
                continue
            seen.add(digest)
            name = f"{family}/{path.name}"
            segmenters[name] = load_segmenter(family, path, device)
            candidates[name] = {"family": family, "checkpoint": str(path), "sha256": digest}
    scores = {name: [] for name in segmenters}
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = pool.map(lambda row: load_arrays(SOURCE, row), rows, buffersize=4)
        for index, sample in enumerate(samples, 1):
            for name, score in score_frame(detector, segmenters, sample, device).items():
                scores[name].append(score)
            if index % 40 == 0 or index == len(rows):
                print(f"Teacher selection: {index}/{len(rows)} validation frames", flush=True)
    for name, values in scores.items():
        candidates[name].update(
            zip(("dice", "recall", "precision"), map(float, np.mean(values, axis=0)), strict=True)
        )
    winners = {
        family: max(
            (entry for entry in candidates.values() if entry["family"] == family),
            key=lambda candidate: (candidate["dice"], candidate["recall"]),
        )
        for family in checkpoints
    }
    return candidates, winners


def write_kd_config(winners):
    cfg = ConfigLoader.load(BASE_CONFIG).to_dict()
    distillation = cfg["training"]["distillation"]
    distillation["teacher_checkpoint"] = winners["hybrid"]["checkpoint"]
    yolo = winners["yolo"]
    distillation["yolo"].update(
        checkpoint=yolo["checkpoint"],
        checkpoint_sha256=yolo["sha256"],
        cache_dir=(JOB / f"yolo_roi_cache_{yolo['sha256'][:12]}").as_posix(),
    )
    ConfigLoader.from_dict(cfg)
    temporary = CONFIG.with_suffix(".tmp")
    temporary.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    temporary.replace(CONFIG)


def main():
    checkpoints = get_checkpoints()
    launch = json.loads((JOB / "logs/launch.json").read_text(encoding="utf-8-sig"))
    detector = Path(launch["detector"])
    manifest = Path(SOURCE.root) / SOURCE.manifest
    audit = json.loads((JOB / "dataset/audit.json").read_text(encoding="utf-8"))
    identity = {
        "detector_sha256": file_hash(detector),
        "source_manifest_sha256": file_hash(manifest),
    }
    if any(audit["recipe"][key] != value for key, value in identity.items()):
        raise ValueError("Selection detector or source manifest differs from the ROI training data")
    cv2.setNumThreads(1)
    rows = [row for row in read_manifest(manifest) if row["split"] == "validation"]
    if not rows:
        raise ValueError("No original-image validation frames")
    with FileLock(".cache/device-locks/cuda-0.lock", timeout=0):
        candidates, winners = select_teachers(checkpoints, detector, rows)
        write_json(
            REPORT,
            {
                **identity,
                "images": len(rows),
                "split": "validation",
                "precision": "FP32",
                "detector_size": DETECTOR_SIZE,
                "detector_confidence": DETECTOR_CONF,
                "segmenter_size": SIZE,
                "yolo_seg_confidence": YOLO_CONF,
                "mask_threshold": MASK_THRESHOLD,
                "candidates": candidates,
                "selected": winners,
            },
        )
        write_kd_config(winners)
    for family, winner in winners.items():
        print(
            f"{family}: {winner['checkpoint']} Dice={winner['dice']:.2%} recall={winner['recall']:.2%}"
        )
    print(f"Selected KD config: {CONFIG}", flush=True)


if __name__ == "__main__":
    main()
