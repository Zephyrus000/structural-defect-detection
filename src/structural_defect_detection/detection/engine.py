"""COCO evaluation and epoch-boundary resumable detection training."""

import io
import re
import time
from collections import defaultdict
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

import torch
import yaml
from filelock import FileLock
from pycocotools.cocoeval import COCOeval

from ..config import _convert
from ..engine import CheckpointManager
from ..utils import file_hash, resolve_device, runtime_metadata, seed_everything, write_json
from .config import DetectionConfig
from .data import detection_loader, validate_prepared
from .models import build_detector, training_losses


def autocast(cfg, device):
    return (
        torch.autocast(device.type, dtype=getattr(torch, cfg.runtime.amp_dtype))
        if cfg.runtime.amp
        else nullcontext()
    )


@torch.inference_mode()
def evaluate(model, cfg, split, device, output=None):
    model.eval()
    loader = detection_loader(cfg, split)
    results = []
    for images, targets in loader:
        with autocast(cfg, device):
            predictions = model([image.to(device, non_blocking=True) for image in images])
        for target, prediction in zip(targets, predictions, strict=True):
            boxes = prediction["boxes"].detach().float().cpu()
            if not torch.isfinite(boxes).all() or not torch.isfinite(prediction["scores"]).all():
                raise FloatingPointError("Non-finite detection prediction")
            boxes[:, 2:] -= boxes[:, :2]
            for box, cls, score in zip(
                boxes.tolist(),
                prediction["labels"].tolist(),
                prediction["scores"].tolist(),
                strict=True,
            ):
                results.append(
                    {
                        "image_id": int(target["image_id"]),
                        "category_id": cls,
                        "bbox": box,
                        "score": score,
                    }
                )
    coco = loader.dataset.coco
    with redirect_stdout(io.StringIO()):
        if results:
            predictions = coco.loadRes(results)
        else:
            predictions = type(coco)()
            predictions.dataset = {
                "images": list(coco.imgs.values()),
                "categories": list(coco.cats.values()),
                "annotations": [],
            }
            predictions.createIndex()
        evaluator = COCOeval(coco, predictions, "bbox")
        evaluator.params.imgIds = loader.dataset.ids
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    keys = (
        "map",
        "map50",
        "map75",
        "map_small",
        "map_medium",
        "map_large",
        "mar1",
        "mar10",
        "mar100",
        "mar_small",
        "mar_medium",
        "mar_large",
    )
    metrics = {k: float(v) if v >= 0 else None for k, v in zip(keys, evaluator.stats, strict=True)}
    per_class = {}
    precision = evaluator.eval["precision"]
    for index, name in enumerate(cfg.data.classes):
        values = precision[:, :, index, 0, -1]
        values = values[values >= 0]
        per_class[name] = float(values.mean()) if values.size else None
    report = {
        "task": "detection",
        "split": split,
        "samples": len(loader.dataset),
        "metrics": metrics,
        "per_class_map": per_class,
        "policy": "COCO bbox AP@[.50:.95], maxDets=100, original image coordinates",
    }
    if output:
        write_json(Path(output) / f"{split}_metrics.json", report)
        write_json(Path(output) / f"{split}_predictions.json", results)
    return report


def load_checkpoint(path, cfg, device):
    state = CheckpointManager.load(path)
    if state.get("task") != "detection":
        raise ValueError("Expected a detection checkpoint")
    saved = _convert(DetectionConfig, state["config"], "detection")
    if saved.model != cfg.model or saved.data.classes != cfg.data.classes:
        raise ValueError("Detection checkpoint architecture/classes differ from config")
    model = build_detector(cfg, initialize=False).to(device)
    model.load_state_dict(state["model"], strict=True)
    return model, state


def train(cfg, run_id, resume=None, dry_run=False):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run-id must be a simple directory name")
    locks = Path(".cache/device-locks")
    locks.mkdir(parents=True, exist_ok=True)
    lock = (
        FileLock(str(locks / f"cuda-{cfg.runtime.device.partition(':')[2] or '0'}.lock"), timeout=0)
        if cfg.runtime.device.startswith("cuda")
        else nullcontext()
    )
    with lock:
        return _train(cfg, run_id, resume, dry_run)


def _train(cfg, run_id, resume, dry_run):
    if dry_run and resume:
        raise ValueError("Detection dry-run cannot resume")
    seed_everything(cfg.training.seed, cfg.runtime.threads)
    device = resolve_device(cfg.runtime.device)
    if (
        cfg.runtime.amp
        and cfg.runtime.amp_dtype == "bfloat16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise ValueError("This GPU does not support BF16")
    data_report = validate_prepared(cfg)
    output = Path(cfg.output.root) / run_id
    if output.exists() and not resume:
        raise FileExistsError(f"Detection output already exists: {output}")
    if resume and Path(resume).resolve().parent != (output / "checkpoints").resolve():
        raise ValueError("Resume checkpoint must belong to this run-id/output root")
    teacher, teacher_hash = None, None
    kd = cfg.training.distillation
    if kd:
        teacher_hash = file_hash(Path(kd.teacher_checkpoint))
        teacher_state = CheckpointManager.load(kd.teacher_checkpoint)
        if teacher_state.get("task") != "detection":
            raise ValueError("Distillation requires a trained detection teacher")
        teacher_cfg = _convert(DetectionConfig, teacher_state["config"], "teacher")
        if (
            teacher_cfg.data.classes != cfg.data.classes
            or teacher_state["identity"]["data_hash"] != data_report["data_hash"]
        ):
            raise ValueError("Teacher class mapping or dataset identity differs from student")
        if (
            teacher_cfg.model.min_size != cfg.model.min_size
            or teacher_cfg.model.max_size != cfg.model.max_size
        ):
            raise ValueError(
                "Detection response distillation requires matching teacher/student image sizes"
            )
        teacher, _ = load_checkpoint(kd.teacher_checkpoint, teacher_cfg, device)
        teacher.eval().requires_grad_(False)
    identity = {
        "experiment_hash": cfg.experiment_hash,
        "data_hash": data_report["data_hash"],
        "teacher_hash": teacher_hash,
        "micro_batch": cfg.runtime.micro_batch,
        "amp": cfg.runtime.amp,
        "amp_dtype": cfg.runtime.amp_dtype,
    }
    model = build_detector(cfg, initialize=not resume).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.training.optimizer.lr,
        weight_decay=cfg.training.optimizer.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.training.epochs)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=cfg.runtime.amp and cfg.runtime.amp_dtype == "float16"
    )
    start_epoch, step, best, history = 0, 0, -1.0, []
    if resume:
        previous = CheckpointManager.load(resume)
        if previous.get("task") != "detection" or previous["identity"] != identity:
            raise ValueError(
                "Detection resume identity differs: config/data/teacher/batch/precision"
            )
        model.load_state_dict(previous["model"], strict=True)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        scaler.load_state_dict(previous["scaler"])
        start_epoch, step, best = previous["next_epoch"], previous["step"], previous["best"]
        history = previous["history"]
        CheckpointManager.restore_rng(previous["rng"])
    output.mkdir(parents=True, exist_ok=bool(resume))
    checkpoints = CheckpointManager(output / "checkpoints")
    (output / "resolved.yaml").write_text(
        yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8"
    )
    write_json(output / "data_report.json", data_report)
    write_json(
        output / ("environment_resume.json" if resume else "environment.json"),
        runtime_metadata(device),
    )
    write_json(
        output / "state.json",
        {"status": "running", "task": "detection", "run_id": run_id, "identity": identity},
    )
    started = time.perf_counter()
    try:
        best_epoch = max((h["epoch"] for h in history if h["validation_map"] == best), default=-1)
        for epoch in range(start_epoch, cfg.training.epochs):
            if (
                cfg.training.early_stop_patience
                and epoch - best_epoch > cfg.training.early_stop_patience
            ):
                break
            model.train()
            epoch_started = time.perf_counter()
            totals, samples, pending = defaultdict(float), 0, 0
            optimizer.zero_grad(set_to_none=True)
            loader = detection_loader(cfg, "train", epoch)
            for index, (images, targets) in enumerate(loader):
                images = [v.to(device, non_blocking=True) for v in images]
                targets = [
                    {k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets
                ]
                with autocast(cfg, device):
                    losses = training_losses(model, images, targets, teacher, kd)
                    loss = sum(losses.values())
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite detection training loss")
                scaler.scale(loss * len(images)).backward()
                pending += len(images)
                samples += len(images)
                for key, value in losses.items():
                    totals[key] += float(value.detach()) * len(images)
                if dry_run:
                    parameters = [p for p in model.parameters() if p.grad is not None]
                    if not parameters or not all(torch.isfinite(p.grad).all() for p in parameters):
                        raise FloatingPointError("Invalid detection dry-run gradient")
                    report = {
                        "task": "detection",
                        "status": "dry_run_completed",
                        "samples": samples,
                        "optimizer_steps": 0,
                        "losses": {k: v / samples for k, v in totals.items()},
                        "parameters": sum(p.numel() for p in model.parameters()),
                        "teacher_hash": teacher_hash,
                    }
                    write_json(output / "result.json", report)
                    write_json(output / "state.json", report)
                    return report
                if pending >= cfg.training.effective_batch or index + 1 == len(loader):
                    scaler.unscale_(optimizer)
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.div_(pending)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), cfg.training.grad_clip, error_if_nonfinite=True
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    step += 1
                    pending = 0
            training_seconds = time.perf_counter() - epoch_started
            validation_started = time.perf_counter()
            validation = evaluate(model, cfg, "validation", device, output)
            score = validation["metrics"]["map"]
            if score is None:
                raise ValueError("Validation has no supervised detection boxes")
            improved = score > best
            if improved:
                best, best_epoch = score, epoch
                write_json(output / "best_validation_metrics.json", validation)
            scheduler.step()
            history.append(
                {
                    "epoch": epoch,
                    "training_losses": {k: v / samples for k, v in totals.items()},
                    "samples": samples,
                    "optimizer_steps": step,
                    "validation_map": score,
                    "training_seconds": training_seconds,
                    "validation_seconds": time.perf_counter() - validation_started,
                }
            )
            state = {
                "format_version": 1,
                "task": "detection",
                "config": cfg.to_dict(),
                "identity": identity,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "rng": CheckpointManager.rng_state(),
                "next_epoch": epoch + 1,
                "step": step,
                "best": best,
                "history": history,
            }
            if improved:
                checkpoints.save("best.pt", state)
            checkpoints.save("last.pt", state)
            write_json(output / "history.json", history)
            print(
                f"epoch={epoch + 1} detection loss={sum(totals.values()) / samples:.5f} mAP={score:.5f}",
                flush=True,
            )
        result = {
            "task": "detection",
            "status": "completed",
            "run_id": run_id,
            "best_validation_map": best,
            "optimizer_steps": step,
            "epochs": len(history),
            "history_seconds": sum(
                h["training_seconds"] + h["validation_seconds"] for h in history
            ),
            "invocation_seconds": time.perf_counter() - started,
            "identity": identity,
        }
        write_json(output / "result.json", result)
        write_json(output / "state.json", result)
        return result
    except BaseException as exc:
        write_json(
            output / "state.json",
            {
                "task": "detection",
                "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                "run_id": run_id,
                "error": str(exc),
                "identity": identity,
            },
        )
        raise
