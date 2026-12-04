"""YOLO26 dispatch for the public detection commands."""

from datetime import datetime, timezone

from ...utils import file_hash, write_json
from .config import load_config


def execute(args, settings):
    from .engine import TASK, check_dependency, dataset, load_checkpoint, setup_runtime, train

    cfg = load_config(settings, args.machine, args.overrides)
    if args.action in ("audit", "prepare"):
        raise ValueError("YOLO26 uses prepared YOLO labels. Use detect validate to check them.")
    if args.action == "validate":
        data = dataset(cfg)
        return {
            "task": TASK,
            "classes": data.names,
            "data_hash": data.fingerprint(),
            "splits": {split: len(images) for split, images in data.splits.items()},
        }
    if args.action == "train":
        run_id = args.run_id or (
            args.resume.parent.parent.name
            if args.resume
            else datetime.now(timezone.utc).strftime("yolo26-%Y%m%dT%H%M%S%f")
        )
        return train(cfg, run_id, args.resume, args.dry_run)

    from .data import build_loader
    from .evaluation import benchmark, evaluate, predict

    check_dependency()
    device = setup_runtime(cfg)
    model, state = load_checkpoint(args.checkpoint, cfg, device)
    checkpoint_hash = file_hash(args.checkpoint)
    if args.action == "evaluate":
        data = dataset(cfg)
        if data.fingerprint() != state["identity"]["data_hash"]:
            raise ValueError("Evaluation data differs from the YOLO26 checkpoint")
        loader = build_loader(
            data,
            args.split,
            cfg.model.image_size,
            1,
            workers=cfg.runtime.workers,
            seed=cfg.training.seed,
        )
        report = evaluate(
            model,
            loader,
            data,
            device,
            confidence=cfg.evaluation.confidence,
            iou=cfg.evaluation.iou,
            output=args.output,
        )
        report.update(
            task=TASK,
            checkpoint_hash=checkpoint_hash,
            device=str(device),
            precision="fp32",
            image_size=cfg.model.image_size,
        )
        write_json(args.output / f"{args.split}_metrics.json", report)
        return report
    predictions = predict(
        model,
        args.input,
        cfg.model.image_size,
        device,
        confidence=cfg.evaluation.confidence,
    )
    predictions.update(
        task=TASK,
        classes=cfg.data.classes,
        checkpoint_hash=checkpoint_hash,
    )
    write_json(args.output / "predictions.json", predictions)
    report = {"images": len(predictions["images"]), "output": str(args.output)}
    if getattr(args, "benchmark", False):
        timing = benchmark(
            model,
            args.input,
            cfg.model.image_size,
            device,
            confidence=cfg.evaluation.confidence,
        )
        timing["checkpoint_hash"] = checkpoint_hash
        write_json(args.output / "benchmark.json", timing)
        report["benchmark"] = timing
    return report
