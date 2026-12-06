"""Select each ROI teacher on original-frame validation Dice and write the KD config."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from structural_defect_detection.config import ConfigLoader, SourceConfig
from structural_defect_detection.data.manifest import load_arrays, read_manifest
from structural_defect_detection.models import build_model
from structural_defect_detection.roi import letterbox, restore
from structural_defect_detection.runtime import device_lock
from structural_defect_detection.utils import file_hash, write_json

from .train_cubit_roi_seg import DEFAULT_SOURCE, RoiRecipe, predicted_crops

DEFAULT_JOB = Path(".cache/cubit_seg_roi_512")
BASE_CONFIG = Path("configs/experiments/cubit_cnn_depthwise_roi_multi_teacher_kd.yaml")
YOLO_CONF = 0.25
MASK_THRESHOLD = 0.50
BATCH = 8


def get_checkpoints(yolo_run: Path, hybrid_run: Path, epochs: int):
    """Find the best and last checkpoints for both completed runs."""
    with (yolo_run / "results.csv").open(newline="", encoding="utf-8") as handle:
        yolo_history = list(csv.DictReader(handle))
    hybrid_state = json.loads((hybrid_run / "state.json").read_text(encoding="utf-8"))
    hybrid_history = json.loads((hybrid_run / "history.json").read_text(encoding="utf-8"))
    if not yolo_history or int(yolo_history[-1]["epoch"]) != epochs:
        raise RuntimeError(f"YOLO11n-seg must complete {epochs} epochs before selection")
    if hybrid_state["status"] != "completed" or len(hybrid_history) != epochs:
        raise RuntimeError(f"Hybrid must complete {epochs} epochs before selection")
    return {
        "yolo": [yolo_run / "weights" / name for name in ("best.pt", "last.pt")],
        "hybrid": [hybrid_run / "checkpoints" / name for name in ("best.pt", "last.pt")],
    }


def load_segmenter(family, path, device, size):
    """Load a teacher and return its reusable batch-to-mask callable."""
    if family == "yolo":
        from ultralytics import YOLO

        model = YOLO(str(path))
        if model.task != "segment" or model.names != {0: "crack"}:
            raise ValueError(f"Expected a crack segmentation model: {path}")

        def predict(batch):
            results = model.predict(
                batch,
                imgsz=size,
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
                else np.zeros((size, size), dtype=np.float32)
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


def prepare_rois(image, boxes, device, size):
    """Transform detector crops to a tensor and retain their geometry."""
    images, geometry = [], []
    for x0, y0, x1, y1 in boxes:
        canvas, transform = letterbox(image[y0:y1, x0:x1], size)
        images.append(canvas)
        geometry.append(transform)
    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device).float().div_(255)
    return tensor, geometry


@torch.inference_mode()
def score_frame(detector, segmenters, sample, device, recipe):
    """Compare each teacher on the original frame after stitching ROI predictions."""
    image, target, valid = sample
    boxes = [bounds for bounds, _ in predicted_crops(detector, image, mining=False, recipe=recipe)]
    if boxes:
        crops, geometry = prepare_rois(image, boxes, device, recipe.size)
    valid = np.asarray(valid, dtype=np.uint8)
    truth = np.asarray(target & valid.astype(bool), dtype=np.uint8)
    positives = cv2.countNonZero(truth)
    scores = {}
    for name, segment in segmenters.items():
        mask = np.zeros_like(truth)
        if boxes:
            maps = [score for batch in crops.split(BATCH) for score in segment(batch)]
            for score, bounds, transform in zip(maps, boxes, geometry, strict=True):
                if score.shape != (recipe.size, recipe.size) or not np.isfinite(score).all():
                    raise ValueError(f"Invalid mask predicted by {name}")
                x0, y0, x1, y1 = bounds
                restored = restore(score, transform, x1 - x0, y1 - y0)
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


def select_teachers(checkpoints, detector_path, rows, recipe, device="cuda:0"):
    """Rank distinct checkpoints per teacher family using mean frame Dice and recall."""
    from ultralytics import YOLO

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
            segmenters[name] = load_segmenter(family, path, device, recipe.size)
            candidates[name] = {"family": family, "checkpoint": str(path), "sha256": digest}
    scores = {name: [] for name in segmenters}
    with ThreadPoolExecutor(max_workers=4) as pool:
        samples = pool.map(lambda row: load_arrays(recipe.source, row), rows, buffersize=4)
        for index, sample in enumerate(samples, 1):
            for name, score in score_frame(detector, segmenters, sample, device, recipe).items():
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


def write_kd_config(winners, base_config, output):
    """Write a validated distillation config that binds both chosen checkpoints."""
    cfg = ConfigLoader.load(base_config).to_dict()
    distillation = cfg["training"]["distillation"]
    distillation["teacher_checkpoint"] = winners["hybrid"]["checkpoint"]
    yolo = winners["yolo"]
    distillation["yolo"].update(
        checkpoint=yolo["checkpoint"],
        checkpoint_sha256=yolo["sha256"],
        cache_dir=(output.parent / f"yolo_roi_cache_{yolo['sha256'][:12]}").as_posix(),
    )
    ConfigLoader.from_dict(cfg)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    temporary.replace(output)


def main(argv=None):
    """Select trained ROI teachers for a job and publish the student configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=DEFAULT_JOB)
    parser.add_argument("--yolo-run", default="yolo11n_seg_cubit_roi_512_e100")
    parser.add_argument("--hybrid-run", default="hybrid_roi_efficient_512_e100")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--base-config", type=Path, default=BASE_CONFIG)
    parser.add_argument("--dataset-root", default=DEFAULT_SOURCE.root)
    parser.add_argument("--manifest", default=DEFAULT_SOURCE.manifest)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    job = args.job
    checkpoints = get_checkpoints(job / "runs" / args.yolo_run, job / "runs" / args.hybrid_run, args.epochs)
    launch = json.loads((job / "logs/launch.json").read_text(encoding="utf-8-sig"))
    detector = Path(launch["detector"])
    audit = json.loads((job / "dataset/audit.json").read_text(encoding="utf-8"))["recipe"]
    device = args.device
    if device not in {"cpu", "cuda"} and not (
        device.startswith("cuda:") and device.removeprefix("cuda:").isdecimal()
    ):
        parser.error("--device must be cpu, cuda, or cuda:<index>")
    recipe = RoiRecipe(
        source=SourceConfig(name=DEFAULT_SOURCE.name, root=args.dataset_root, manifest=args.manifest),
        size=audit["imgsz"],
        detector_size=audit["detector_imgsz"],
        detector_confidence=audit["confidence"],
        mining_confidence=audit["negative_mining_confidence"],
        device="cpu" if device == "cpu" else int(device.partition(":")[2] or 0),
    )
    manifest = recipe.manifest
    output = job / "selected_multi_teacher_roi.yaml"
    identity = {
        "detector_sha256": file_hash(detector),
        "source_manifest_sha256": file_hash(manifest),
    }
    if any(audit[key] != value for key, value in identity.items()):
        raise ValueError("Selection detector or source manifest differs from the ROI training data")
    cv2.setNumThreads(1)
    rows = [row for row in read_manifest(manifest) if row["split"] == "validation"]
    if not rows:
        raise ValueError("No original-image validation frames")
    with device_lock(device):
        candidates, winners = select_teachers(checkpoints, detector, rows, recipe, device)
        write_json(
            job / "teacher_roi_selection.json",
            {
                **identity,
                "images": len(rows),
                "split": "validation",
                "precision": "FP32",
                "detector_size": recipe.detector_size,
                "detector_confidence": recipe.detector_confidence,
                "segmenter_size": recipe.size,
                "yolo_seg_confidence": YOLO_CONF,
                "mask_threshold": MASK_THRESHOLD,
                "candidates": candidates,
                "selected": winners,
            },
        )
        write_kd_config(winners, args.base_config, output)
    for family, winner in winners.items():
        print(
            f"{family}: {winner['checkpoint']} Dice={winner['dice']:.2%} recall={winner['recall']:.2%}"
        )
    print(f"Selected KD config: {output}", flush=True)


if __name__ == "__main__":
    main()
