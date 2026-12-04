"""Epoch-resumable supervised YOLO26 training and CUPID distillation."""

import os
import re
import time
from collections import defaultdict
from contextlib import ExitStack
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import yaml
from filelock import FileLock

from ...engine import CheckpointManager
from ...utils import file_hash, resolve_device, runtime_metadata, seed_everything, write_json
from .config import ULTRALYTICS_VERSION, YoloConfig
from .data import YoloData, build_loader, move_batch

TASK = "yolo26_detection"


def check_dependency() -> None:
    try:
        installed = version("ultralytics")
    except PackageNotFoundError:
        installed = None
    if installed != ULTRALYTICS_VERSION:
        raise RuntimeError(
            f"YOLO26 requires ultralytics=={ULTRALYTICS_VERSION}; install the 'yolo26' extra."
        )


def dataset(cfg: YoloConfig) -> YoloData:
    data = YoloData.from_yaml(Path(cfg.data.yaml))
    if tuple(data.names) != cfg.data.classes:
        raise ValueError(
            f"Unexpected YOLO26 class mapping: {data.names}, expected {cfg.data.classes}"
        )
    return data


def setup_runtime(cfg: YoloConfig) -> torch.device:
    seed_everything(cfg.training.seed, cfg.runtime.threads)
    device_name = "cuda:0" if cfg.runtime.device == "cuda" else cfg.runtime.device
    device = resolve_device(device_name)
    torch.set_float32_matmul_precision("highest")
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    return device


def _read_checkpoint(path: Path, cfg: YoloConfig) -> dict:
    state = CheckpointManager.load(path)
    saved = state.get("config", {})
    if (
        state.get("task") != TASK
        or saved.get("model", {}).get("architecture") != cfg.model.architecture
        or tuple(saved.get("data", {}).get("classes", ())) != cfg.data.classes
    ):
        raise ValueError("YOLO26 checkpoint architecture/classes differ from config")
    if state["identity"]["ultralytics"] != ULTRALYTICS_VERSION:
        raise ValueError("YOLO26 checkpoint was created by an incompatible Ultralytics version")
    return state


def load_checkpoint(path: Path, cfg: YoloConfig, device: torch.device):
    from .models import build_model

    state = _read_checkpoint(path, cfg)
    model = build_model(cfg.model.architecture, len(cfg.data.classes))
    model.load_state_dict(state["model"], strict=True)
    # Standalone inference uses only the one-to-one towers.
    model.model[-1].fuse()
    return model.to(device).eval(), state


def _load_teacher(cfg, device, data_hash):
    from .models import build_model

    kd = cfg.training.distillation
    if kd is None:
        return None, None
    path = Path(kd.teacher_checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Teacher checkpoint missing: {path}. Train the Teacher first.")
    digest = file_hash(path)
    state = CheckpointManager.load(path)
    saved = state.get("config", {})
    if (
        state.get("task") != TASK
        or saved.get("model", {}).get("architecture") != "teacher"
        or tuple(saved.get("data", {}).get("classes", ())) != cfg.data.classes
        or tuple(saved["model"]["image_size"]) != cfg.model.image_size
        or state["identity"]["data_hash"] != data_hash
        or state["identity"]["ultralytics"] != ULTRALYTICS_VERSION
        or state["next_epoch"] < 1
    ):
        raise ValueError("Teacher checkpoint must match the Student data, classes and input size")
    teacher = build_model("teacher", len(cfg.data.classes))
    teacher.load_state_dict(state["model"], strict=True)
    return teacher.to(device).float().eval().requires_grad_(False), digest


def _identity(cfg, device, data_hash, teacher_hash, pretrained_hash):
    settings = cfg.to_dict()
    settings.pop("output")
    settings["data"].pop("yaml")
    settings["model"].pop("pretrained")
    kd = settings["training"]["distillation"]
    if kd:
        kd.pop("teacher_checkpoint")
    return {
        "settings": settings,
        "device": str(device),
        "data_hash": data_hash,
        "teacher_hash": teacher_hash,
        "pretrained_hash": pretrained_hash,
        "ultralytics": ULTRALYTICS_VERSION,
    }


def train(cfg: YoloConfig, run_id: str, resume: Path | None, dry_run: bool) -> dict:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("run-id must be a simple directory name")
    if dry_run and resume:
        raise ValueError("YOLO26 dry-run cannot resume")
    root = Path(cfg.output.root)
    output = root / run_id
    if resume and resume.resolve() != (output / "checkpoints/last.pt").resolve():
        raise ValueError("Resume requires checkpoints/last.pt from the selected run-id/output")
    check_dependency()
    lock_root = Path(".cache/device-locks")
    lock_root.mkdir(parents=True, exist_ok=True)
    run_lock_root = root / ".locks"
    run_lock_root.mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        locks.enter_context(FileLock(str(run_lock_root / f"{run_id}.lock"), timeout=0))
        if cfg.runtime.device.startswith("cuda"):
            index = int(cfg.runtime.device.partition(":")[2] or 0)
            locks.enter_context(FileLock(str(lock_root / f"cuda-{index}.lock"), timeout=0))
        output.mkdir(parents=True, exist_ok=bool(resume))
        return _train(cfg, run_id, output, resume, dry_run)


def _log(output: Path, message: str) -> None:
    line = f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {message}"
    with (output / "train.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def _make_training_model(cfg, device, previous, pretrained):
    from ultralytics.utils import DEFAULT_CFG_DICT, IterableSimpleNamespace

    from .models import build_model

    model = build_model(cfg.model.architecture, len(cfg.data.classes), pretrained=pretrained)
    model.to(device).float()
    model.args = IterableSimpleNamespace(**{**DEFAULT_CFG_DICT, "epochs": cfg.training.epochs})
    model.criterion = model.init_criterion()
    if previous:
        model.load_state_dict(previous["model"], strict=True)
        for _ in range(previous["next_epoch"]):
            model.criterion.update()
    return model


def _train(cfg, run_id, output, resume, dry_run):
    progress = {
        "task": TASK,
        "run_id": run_id,
        "pid": os.getpid(),
        "epoch": 0,
        "optimizer_steps": 0,
        "precision": "amp_bf16" if cfg.runtime.amp else "fp32",
    }
    if not resume:
        (output / "resolved.yaml").write_text(
            yaml.safe_dump(cfg.to_dict(), sort_keys=False), encoding="utf-8"
        )
    write_json(output / "state.json", {**progress, "status": "initializing"})
    _log(
        output,
        f"{'resuming' if resume else 'starting'} {run_id} {progress['precision']} "
        f"shape={cfg.model.image_size}",
    )
    try:
        return _fit(cfg, output, resume, dry_run, progress)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        write_json(output / "state.json", {**progress, "status": status, "error": str(exc)})
        _log(output, f"{status} epoch={progress['epoch']} {type(exc).__name__} {exc}")
        raise


def _fit(cfg, output, resume, dry_run, progress):
    from .evaluation import evaluate
    from .kd import Distillation, KDSchedule
    from .plots import save_plots

    device = setup_runtime(cfg)
    if cfg.runtime.amp and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("YOLO26 AMP requires native BF16 support on the selected CUDA device")
    data = dataset(cfg)
    data_hash = data.fingerprint()
    teacher, teacher_hash = _load_teacher(cfg, device, data_hash)
    previous = _read_checkpoint(resume, cfg) if resume else None
    pretrained = Path(cfg.model.pretrained) if cfg.model.pretrained and not resume else None
    if pretrained is not None and not pretrained.is_file():
        raise FileNotFoundError(f"Pretrained weights missing: {pretrained}")
    pretrained_hash = (
        previous["identity"]["pretrained_hash"]
        if previous
        else (file_hash(pretrained) if pretrained is not None else None)
    )
    identity = _identity(cfg, device, data_hash, teacher_hash, pretrained_hash)
    if previous:
        previous["identity"]["settings"]["training"].setdefault("early_stop_patience", 0)
    if previous and (previous["identity"] != identity or "optimizer" not in previous):
        raise ValueError(
            "YOLO26 resume requires matching data, Teacher, configuration and training precision"
        )

    model = _make_training_model(cfg, device, previous, pretrained)
    kd = cfg.training.distillation
    distillation = None
    schedule = None
    if kd:
        distillation = Distillation(model, teacher, box_weight=kd.box_weight).to(device)
        schedule = KDSchedule(
            feature_start=kd.feature_start,
            feature_ramp=kd.feature_ramp,
            feature_weight=kd.feature_weight,
            cross_start=kd.cross_start,
            cross_ramp=kd.cross_ramp,
            cross_weight=kd.cross_weight,
        )
    params = [p for p in model.parameters() if p.requires_grad]
    if distillation is not None:
        params.extend(distillation.parameters())
    training = cfg.training
    optimizer = torch.optim.AdamW(
        params, lr=training.optimizer.lr, weight_decay=training.optimizer.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=training.epochs)
    loader = build_loader(
        data,
        "train",
        cfg.model.image_size,
        cfg.runtime.micro_batch,
        workers=cfg.runtime.workers,
        seed=training.seed,
        augment=cfg.data.augment,
        pin_memory=device.type == "cuda",
    )
    validation_loader = build_loader(
        data,
        "validation",
        cfg.model.image_size,
        cfg.runtime.micro_batch,
        workers=cfg.runtime.workers,
        seed=training.seed,
        pin_memory=device.type == "cuda",
    )
    checkpoints = CheckpointManager(output / "checkpoints") if not dry_run else None
    start, step, best, history = 0, 0, -1.0, []
    if previous:
        start, step, best, history = (
            previous["next_epoch"],
            previous["step"],
            previous["best"],
            previous["history"],
        )
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        if distillation is not None:
            distillation.load_state_dict(previous["adapters"], strict=True)
        loader.generator.set_state(previous["loader_rng"])
        CheckpointManager.restore_rng(previous["rng"])
        # Recover best if interrupted just after the atomic last checkpoint write.
        if history[-1]["is_best"]:
            _save_best(checkpoints, output, previous)
        write_json(output / "history.json", history)
        write_json(output / "validation_metrics.json", previous["validation"])
        save_plots(output, history)
    transfer = getattr(model, "pretrained_report", None)
    if transfer is not None and not resume:
        write_json(output / "pretrained.json", transfer)
    environment = runtime_metadata(device)
    environment["packages"]["ultralytics"] = ULTRALYTICS_VERSION
    write_json(output / ("environment_resume.json" if resume else "environment.json"), environment)
    write_json(
        output / "data_report.json",
        {
            "data_hash": data_hash,
            "classes": data.names,
            "splits": {name: len(images) for name, images in data.splits.items()},
        },
    )
    progress.update(identity=identity, optimizer_steps=step, epoch=start)
    del previous

    best_epoch = max((row["epoch"] for row in history if row["is_best"]), default=0)
    patience = training.early_stop_patience
    for epoch in range(start, training.epochs):
        if patience and best_epoch and epoch - best_epoch >= patience:
            break
        weights = schedule.weights(epoch) if schedule is not None else (0.0, 0.0)
        if dry_run and kd:
            weights = (kd.feature_weight, kd.cross_weight)
        phase = "crosskd" if weights[1] else "feature_kd" if weights[0] else "supervised"
        progress.update(
            epoch=epoch + 1,
            batch=0,
            phase=phase,
            feature_weight=weights[0],
            cross_weight=weights[1],
        )
        write_json(output / "state.json", {**progress, "status": "running"})
        _log(output, f"epoch={epoch + 1}/{training.epochs} {phase} weights={weights}")
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_report = _train_epoch(
            model,
            distillation,
            loader,
            optimizer,
            params,
            device,
            cfg,
            weights,
            dry_run,
            progress,
            output,
        )
        training_report.update(
            training_seconds=time.perf_counter() - started,
            peak_vram_bytes=torch.cuda.max_memory_allocated(device)
            if device.type == "cuda"
            else None,
        )
        if dry_run:
            result = {**progress, **training_report, "status": "dry_run_completed"}
            return _complete(output, result)

        validation_started = time.perf_counter()
        validation = evaluate(
            model,
            validation_loader,
            data,
            device,
            confidence=cfg.evaluation.confidence,
            iou=cfg.evaluation.iou,
        )
        score = validation["map_50_95"]
        if score is None:
            raise ValueError("YOLO26 validation has no labeled boxes")
        improved = score > best
        if improved:
            best, best_epoch = score, epoch + 1
        model.criterion.update()
        scheduler.step()
        history.append(
            {
                "epoch": epoch + 1,
                "phase": phase,
                "optimizer_steps": progress["optimizer_steps"],
                "feature_weight": weights[0],
                "cross_weight": weights[1],
                "learning_rate": learning_rate,
                **training_report,
                "validation_map": score,
                "validation_metrics": validation,
                "is_best": improved,
                "epochs_without_improvement": epoch + 1 - best_epoch,
                "validation_seconds": time.perf_counter() - validation_started,
            }
        )
        state = {
            "format_version": 1,
            "task": TASK,
            "config": cfg.to_dict(),
            "identity": identity,
            "model": model.state_dict(),
            "next_epoch": epoch + 1,
            "best": best,
            "validation": validation,
            "step": progress["optimizer_steps"],
            "history": history,
            "adapters": distillation.state_dict() if distillation is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": CheckpointManager.rng_state(),
            "loader_rng": loader.generator.get_state(),
        }
        checkpoints.save("last.pt", state)
        if improved:
            _save_best(checkpoints, output, state)
        write_json(output / "history.json", history)
        write_json(output / "validation_metrics.json", validation)
        progress.update(
            best_epoch=best_epoch,
            best_validation_map=best,
            epochs_without_improvement=epoch + 1 - best_epoch,
        )
        save_plots(output, history)
        write_json(output / "state.json", {**progress, "status": "epoch_completed"})
        _log(
            output,
            f"epoch={epoch + 1} loss={training_report['losses']['total']:.5f} mAP={score:.5f}",
        )

    return _complete(
        output,
        {
            **progress,
            "status": "completed",
            "best_validation_map": best,
            "best_epoch": best_epoch,
            "stop_reason": "early_stopping" if len(history) < training.epochs else "max_epochs",
            "epochs": len(history),
            "checkpoint": str(output / "checkpoints/best.pt"),
        },
    )


def _save_best(checkpoints, output, state):
    checkpoints.save(
        "best.pt",
        {
            key: state[key]
            for key in (
                "format_version",
                "task",
                "config",
                "identity",
                "model",
                "next_epoch",
                "best",
            )
        },
    )
    write_json(output / "best_validation_metrics.json", state["validation"])


def _teacher_amp_predictions(model, images):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = model(images)
    # The pinned native loss uses neck features only for the anchor grids (shape, dtype, device).
    return {
        key: {
            **branch,
            "boxes": branch["boxes"].float(),
            "scores": branch["scores"].float(),
            "feats": [feature[:, :1].detach().float() for feature in branch["feats"]],
        }
        for key, branch in predictions.items()
    }


def _train_epoch(
    model, distillation, loader, optimizer, params, device, cfg, weights, dry_run, progress, output
):
    from .kd import detection_loss

    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals = defaultdict(float)
    samples, pending, gradient_updates, norm_sum = 0, 0, 0, 0.0
    feature, cross = weights
    for index, batch in enumerate(loader, start=1):
        progress["batch"] = index
        batch = move_batch(batch, device)
        images = batch["img"]
        count = images.shape[0]
        if feature or cross:
            predictions, splices = distillation.predict_student(images, capture_cross=bool(cross))
        elif cfg.runtime.amp:
            predictions, splices = _teacher_amp_predictions(model, images), None
        else:
            predictions, splices = model(images), None
        native, items, foreground = detection_loss(
            model, predictions, batch, need_foreground=bool(cross)
        )
        native = native.sum()
        losses = {**items, "native": native.detach() / count}
        loss = native
        if feature or cross:
            kd_losses = distillation(
                images,
                predictions,
                foreground,
                feature_weight=feature,
                cross_weight=cross,
                cross_features=splices,
            )
            loss = loss + kd_losses["total"] * count
            losses.update({f"kd_{key}": value.detach() for key, value in kd_losses.items()})
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite YOLO26 loss at batch {index}")
        loss.backward()
        losses["total"] = loss.detach() / count
        pending += count
        samples += count
        for key, value in losses.items():
            totals[key] += float(value.detach()) * count
        if dry_run or pending >= cfg.training.effective_batch or index == len(loader):
            with torch.no_grad():
                for param in params:
                    if param.grad is not None:
                        param.grad.div_(pending)
            if not any(param.grad is not None for param in params):
                raise RuntimeError("YOLO26 training produced no gradients")
            norm = torch.nn.utils.clip_grad_norm_(
                params,
                cfg.training.grad_clip,
                error_if_nonfinite=True,
            )
            norm_sum += float(norm)
            gradient_updates += 1
            if dry_run:
                break
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            progress["optimizer_steps"] += 1
            pending = 0
        if index == 1 or index % 25 == 0:
            write_json(output / "state.json", {**progress, "status": "running"})
            _log(
                output,
                f"epoch={progress['epoch']} batch={index}/{len(loader)} loss={float(loss.detach()) / count:.5f}",
            )
    return {
        "samples": samples,
        "losses": {key: total / samples for key, total in totals.items()},
        "gradient_norm": norm_sum / gradient_updates,
        "input_shape": list(images.shape),
    }


def _complete(output, result):
    write_json(output / "result.json", result)
    write_json(output / "state.json", result)
    _log(output, f"{result['status']} optimizer_steps={result['optimizer_steps']}")
    return result
