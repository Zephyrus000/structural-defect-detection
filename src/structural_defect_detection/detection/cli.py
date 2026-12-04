"""Public `sdd detect` commands."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..config import ConfigLoader
from ..data.manifest import safe_path
from ..utils import file_hash, resolve_device, seed_everything, write_json
from .config import load_config
from .data import audit_release, prepare, validate_prepared
from .engine import autocast, evaluate, load_checkpoint, train


def register(commands):
    actions = commands.add_parser("detect", help="CUBIT-Det bounding-box detection").add_subparsers(
        dest="action", required=True
    )
    for name in ("audit", "prepare", "validate", "train", "evaluate", "predict"):
        command = actions.add_parser(name)
        command.add_argument("--config", type=Path, required=True)
        command.add_argument("--machine", type=Path)
        command.add_argument("--set", dest="overrides", action="append", default=[])
        if name == "train":
            command.add_argument("--run-id")
            command.add_argument("--resume", type=Path)
            command.add_argument("--dry-run", action="store_true")
        if name in ("evaluate", "predict"):
            command.add_argument("--checkpoint", type=Path, required=True)
            command.add_argument("--output", type=Path, required=True)
        if name == "evaluate":
            command.add_argument("--split", choices=("validation", "test"), required=True)
        if name == "predict":
            command.add_argument("--input", type=Path, required=True)
            command.add_argument("--benchmark", action="store_true", help="Measure YOLO26 latency")


def execute(args):
    settings = ConfigLoader._read(args.config)
    if settings.get("backend") == "yolo26":
        from .yolo26.cli import execute as execute_yolo26

        return execute_yolo26(args, settings)
    if getattr(args, "benchmark", False):
        raise ValueError("--benchmark requires a YOLO26 configuration")
    cfg = load_config(args.config, args.machine, args.overrides)
    if args.action == "audit":
        report = audit_release(cfg)
        path = safe_path(Path(cfg.data.root), cfg.data.prepared) / "release_audit.json"
        write_json(path, report)
        return report
    if args.action == "prepare":
        return prepare(cfg)
    if args.action == "validate":
        return validate_prepared(cfg)
    if args.action == "train":
        run_id = args.run_id or (
            args.resume.parent.parent.name
            if args.resume
            else datetime.now(timezone.utc).strftime("det-%Y%m%dT%H%M%S%f")
        )
        return train(cfg, run_id, args.resume, args.dry_run)
    seed_everything(cfg.training.seed, cfg.runtime.threads)
    device = resolve_device(cfg.runtime.device)
    model, state = load_checkpoint(args.checkpoint, cfg, device)
    if args.action == "evaluate":
        report = validate_prepared(cfg)
        if state["identity"]["data_hash"] != report["data_hash"]:
            raise ValueError("Evaluation data differs from the detection checkpoint")
        return evaluate(model, cfg, args.split, device, args.output)
    model.eval()
    files = (
        sorted(p for p in args.input.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if args.input.is_dir()
        else [args.input]
    )
    if not files:
        raise ValueError("No input images for detection")
    predictions = []
    with torch.inference_mode():
        for path in files:
            with Image.open(path) as handle:
                image = (
                    torch.from_numpy(np.array(handle.convert("RGB")))
                    .permute(2, 0, 1)
                    .float()
                    .div_(255)
                )
            with autocast(cfg, device):
                result = model([image.to(device)])[0]
            if not all(torch.isfinite(result[k]).all() for k in ("boxes", "scores")):
                raise FloatingPointError("Non-finite detection prediction")
            predictions.append(
                {
                    "image": str(path),
                    "boxes_xyxy": result["boxes"].float().cpu().tolist(),
                    "scores": result["scores"].float().cpu().tolist(),
                    "labels": result["labels"].cpu().tolist(),
                }
            )
    write_json(
        args.output / "predictions.json",
        {
            "classes": cfg.data.classes,
            "label_ids": "1-based, 0 is background",
            "checkpoint_hash": file_hash(args.checkpoint),
            "images": predictions,
        },
    )
    return {"images": len(predictions), "output": str(args.output)}
