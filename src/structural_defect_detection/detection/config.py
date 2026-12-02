"""Typed detection settings, using the project's YAML inheritance and overrides."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from ..config import (
    ConfigLoader,
    OptimizerConfig,
    OutputConfig,
    RuntimeConfig,
    _convert,
    merge,
    set_value,
    stable_hash,
)


@dataclass(frozen=True)
class DetectionDataConfig:
    root: str = "data/CUBIT-Det"
    prepared: str = "prepared/detection_v1"
    classes: tuple[str, ...] = ("crack", "spalling", "moisture")
    augment: bool = True


@dataclass(frozen=True)
class DetectionModelConfig:
    name: str = "fasterrcnn_resnet50_fpn"
    pretrained: bool = True
    min_size: int = 640
    max_size: int = 1024
    detections_per_image: int = 100


@dataclass(frozen=True)
class DetectionKDConfig:
    teacher_checkpoint: str
    weight: float = 0.3
    temperature: float = 2.0
    score_threshold: float = 0.5
    max_proposals: int = 128
    box_weight: float = 1.0


@dataclass(frozen=True)
class DetectionTrainingConfig:
    seed: int = 42
    epochs: int = 50
    effective_batch: int = 8
    optimizer: OptimizerConfig = OptimizerConfig(lr=0.0001)
    early_stop_patience: int = 10
    grad_clip: float = 10.0
    distillation: DetectionKDConfig | None = None


@dataclass(frozen=True)
class DetectionConfig:
    data: DetectionDataConfig = DetectionDataConfig()
    model: DetectionModelConfig = DetectionModelConfig()
    training: DetectionTrainingConfig = DetectionTrainingConfig()
    runtime: RuntimeConfig = RuntimeConfig()
    output: OutputConfig = OutputConfig(root=".cache/detection_runs")

    def to_dict(self):
        return asdict(self)

    @property
    def experiment_hash(self):
        value = self.to_dict()
        value.pop("runtime")
        value.pop("output")
        value["data"].pop("root")
        value["data"].pop("prepared")
        return stable_hash(value)


def load_config(path, machine=None, overrides=()):
    value = merge(asdict(DetectionConfig()), ConfigLoader._read(Path(path)))
    if machine:
        settings = yaml.safe_load(Path(machine).read_text(encoding="utf-8"))
        if not isinstance(settings, dict) or settings.keys() - {"runtime", "output", "roots"}:
            raise ValueError("Detection machine allows only runtime, output, roots")
        roots = settings.pop("roots", {})
        if not isinstance(roots, dict) or roots.keys() - {"cubit-det"}:
            raise ValueError("Detection machine roots must use cubit-det")
        value = merge(value, settings)
        if "cubit-det" in roots:
            value["data"]["root"] = roots["cubit-det"]
    for entry in overrides or ():
        key, separator, text = entry.partition("=")
        if not separator:
            raise ValueError("Overrides require dotted.key=value")
        set_value(value, key, yaml.safe_load(text))
    cfg = _convert(DetectionConfig, value, "detection")
    m, t, r = cfg.model, cfg.training, cfg.runtime
    if not cfg.data.classes or len(set(cfg.data.classes)) != len(cfg.data.classes):
        raise ValueError("Detection classes must be nonempty and unique")
    if m.name not in ("fasterrcnn_resnet50_fpn", "fasterrcnn_mobilenet_v3_large_fpn"):
        raise ValueError("Unknown detection model")
    if not 32 <= m.min_size <= m.max_size or m.detections_per_image < 1:
        raise ValueError("Invalid detection image size or detection limit")
    if t.epochs < 1 or t.seed < 0 or t.early_stop_patience < 0 or t.grad_clip <= 0:
        raise ValueError("Invalid detection training settings")
    if r.micro_batch < 1 or t.effective_batch < 1 or t.effective_batch % r.micro_batch:
        raise ValueError("effective_batch must be a positive multiple of micro_batch")
    if t.optimizer.lr <= 0 or t.optimizer.weight_decay < 0:
        raise ValueError("Invalid optimizer settings")
    if r.workers < 0 or r.threads < 1 or r.amp_dtype not in ("bfloat16", "float16"):
        raise ValueError("Invalid detection runtime")
    if r.device != "cpu" and not r.device.startswith("cuda"):
        raise ValueError("Detection device must be cpu or cuda[:index]")
    if r.amp and not r.device.startswith("cuda"):
        raise ValueError("Detection AMP requires CUDA")
    kd = t.distillation
    if kd and (
        not kd.teacher_checkpoint
        or kd.weight <= 0
        or kd.temperature <= 0
        or not 0 <= kd.score_threshold <= 1
        or kd.max_proposals < 1
        or kd.box_weight < 0
    ):
        raise ValueError("Invalid detection distillation settings")
    return cfg
