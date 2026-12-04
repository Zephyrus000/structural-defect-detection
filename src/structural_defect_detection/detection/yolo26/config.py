"""Typed settings for fixed-shape YOLO26 training."""

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from ...config import OptimizerConfig, OutputConfig, RuntimeConfig, _convert, merge, set_value

ULTRALYTICS_VERSION = "8.4.225"


@dataclass(frozen=True)
class DataConfig:
    yaml: str = "data/CUBIT-Det/prepared/yolo11/data.yaml"
    classes: tuple[str, ...] = ("crack", "spalling", "moisture")
    augment: bool = True


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "teacher"
    pretrained: str | None = None
    image_size: tuple[int, int] = (1088, 1920)


@dataclass(frozen=True)
class DistillationConfig:
    teacher_checkpoint: str = ""
    feature_start: int = 5
    feature_ramp: int = 5
    feature_weight: float = 1.0
    cross_start: int = 10
    cross_ramp: int = 10
    cross_weight: float = 0.5
    box_weight: float = 1.0


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    epochs: int = 80
    early_stop_patience: int = 0
    effective_batch: int = 8
    optimizer: OptimizerConfig = OptimizerConfig(lr=0.0003, weight_decay=0.0005)
    grad_clip: float = 10.0
    distillation: DistillationConfig | None = None


@dataclass(frozen=True)
class EvaluationConfig:
    confidence: float = 0.25
    iou: float = 0.5


@dataclass(frozen=True)
class YoloConfig:
    backend: str = "yolo26"
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    runtime: RuntimeConfig = RuntimeConfig(micro_batch=1)
    output: OutputConfig = OutputConfig(root="artifacts/detection")

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(settings: dict, machine: Path | None, overrides: list[str]) -> YoloConfig:
    value = merge(asdict(YoloConfig()), settings)
    distillation = (
        value["training"].get("distillation") if isinstance(value["training"], dict) else None
    )
    if isinstance(distillation, dict):
        value["training"]["distillation"] = merge(
            asdict(DistillationConfig()),
            distillation,
        )
    if machine:
        local = yaml.safe_load(machine.read_text(encoding="utf-8"))
        if not isinstance(local, dict) or local.keys() - {"runtime", "output", "roots"}:
            raise ValueError("YOLO26 machine config allows runtime, output and roots")
        roots = local.pop("roots", {})
        if not isinstance(roots, dict) or roots.keys() - {"cubit-det"}:
            raise ValueError("YOLO26 machine roots must use cubit-det")
        if "cubit-det" in roots:
            value["data"]["yaml"] = str(Path(roots["cubit-det"]) / "prepared/yolo11/data.yaml")
        value = merge(value, local)
    for entry in overrides:
        key, separator, text = entry.partition("=")
        if not separator:
            raise ValueError("Overrides require dotted.key=value")
        set_value(value, key, yaml.safe_load(text))
    cfg = _convert(YoloConfig, value, "yolo26")
    validate(cfg)
    return cfg


def validate(cfg: YoloConfig) -> None:
    model, training, runtime = cfg.model, cfg.training, cfg.runtime
    if cfg.backend != "yolo26" or model.architecture not in {"teacher", "student"}:
        raise ValueError("YOLO26 architecture must be teacher or student")
    if not cfg.data.classes or len(set(cfg.data.classes)) != len(cfg.data.classes):
        raise ValueError("YOLO26 class names must be nonempty and unique")
    if any(size < 64 or size % 32 for size in model.image_size):
        raise ValueError("YOLO26 image_size is [height, width], each a multiple of 32 and >= 64")
    if (
        training.epochs < 1
        or training.seed < 0
        or training.early_stop_patience < 0
        or training.grad_clip <= 0
    ):
        raise ValueError("Invalid YOLO26 training settings")
    if training.optimizer.lr <= 0 or training.optimizer.weight_decay < 0:
        raise ValueError("Invalid YOLO26 optimizer settings")
    if min(training.effective_batch, runtime.micro_batch) < 1 or (
        training.effective_batch % runtime.micro_batch
    ):
        raise ValueError("effective_batch must be a positive multiple of micro_batch")
    if (
        not re.fullmatch(r"cpu|cuda(?::\d+)?", runtime.device)
        or runtime.threads < 1
        or runtime.workers < 0
    ):
        raise ValueError("Invalid YOLO26 runtime settings")
    if runtime.amp and (
        model.architecture != "teacher"
        or not runtime.device.startswith("cuda")
        or runtime.amp_dtype != "bfloat16"
    ):
        raise ValueError("YOLO26 AMP supports bfloat16 on CUDA for Teacher fine-tuning")
    if not (0 < cfg.evaluation.confidence <= 1 and 0 < cfg.evaluation.iou <= 1):
        raise ValueError("Evaluation confidence and IoU must be in (0, 1]")
    kd = training.distillation
    if kd and (
        model.architecture != "student"
        or not kd.teacher_checkpoint
        or not 0 <= kd.feature_start < kd.cross_start < training.epochs
        or min(kd.feature_ramp, kd.cross_ramp) < 1
        or min(kd.feature_weight, kd.cross_weight) <= 0
        or kd.box_weight < 0
    ):
        raise ValueError("Invalid progressive YOLO26 distillation settings")
