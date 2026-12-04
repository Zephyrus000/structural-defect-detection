"""YOLO26l Teacher and a CUPID backbone with a native YOLO26n neck and head.

Teacher enhancements adapt DSEM and GFIM from https://doi.org/10.1080/10095020.2026.2709944
and DFEM from https://doi.org/10.3390/s26123892. The Student adapts the main
CUPID path from https://doi.org/10.1109/ICRA55743.2025.11127758.
"""

from collections import Counter
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models.swin_transformer import SwinTransformerBlock
from torchvision.ops import DeformConv2d
from ultralytics.cfg import get_cfg
from ultralytics.nn.modules import Conv, Detect, HGStem
from ultralytics.nn.tasks import DetectionModel, load_checkpoint, yaml_model_load
from ultralytics.utils.torch_utils import initialize_weights


class DeformableConv(nn.Module):
    """Learn spatial offsets, initialized to the corresponding regular convolution."""

    def __init__(self, channels: int, kernel: int, *, dilation: int = 1, groups: int = 1):
        super().__init__()
        self.offset = nn.Conv2d(channels, 2 * kernel**2, 3, padding=1)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)
        self.conv = DeformConv2d(
            channels,
            channels,
            kernel,
            padding=(kernel // 2) * dilation,
            dilation=dilation,
            groups=groups,
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(x, self.offset(x))


class DSEM(nn.Module):
    """Deep semantic enhancement with residual deformable large-kernel attention."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 4
        self.reduce = Conv(channels, hidden, 1, act=nn.GELU())
        self.attention = nn.Sequential(
            DeformableConv(hidden, 5, groups=hidden),
            DeformableConv(hidden, 7, dilation=3, groups=hidden),
            Conv(hidden, hidden, 1, act=False),
        )
        self.project = Conv(hidden, channels, 1, act=False)
        self.gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.reduce(x)
        return x + self.gain * self.project(reduced * self.attention(reduced))


class GFIM(nn.Module):
    """P5 deformable sampling followed by regular and shifted Swin windows."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 4
        self.reduce = Conv(channels, hidden, 1, act=False)
        self.deform = DeformableConv(hidden, 3)
        self.transformer = nn.Sequential(
            SwinTransformerBlock(hidden, 4, [8, 8], [0, 0], mlp_ratio=2),
            SwinTransformerBlock(hidden, 4, [8, 8], [4, 4], mlp_ratio=2),
        )
        self.project = Conv(hidden, channels, 1, act=False)
        self.gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        features = F.gelu(self.deform(self.reduce(x)))
        features = self.transformer(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return x + self.gain * self.project(features)


class DFEM(nn.Module):
    """Upsample with resolution round-trip refinement and a local edge residual."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = channels // 4
        self.reduce = nn.Conv2d(channels, hidden, 1, bias=False)
        self.norm = nn.BatchNorm2d(hidden)
        self.downsample = Conv(hidden, hidden, 3, s=2, g=hidden, act=False)
        self.stable = Conv(hidden, hidden, 3, g=hidden, act=False)
        self.detail = Conv(hidden, hidden, 3, g=hidden, act=False)
        self.refine = Conv(2 * hidden, hidden, 1, act=nn.GELU())
        self.edge = Conv(hidden, hidden, 1, act=nn.Sigmoid())
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(2 * hidden, hidden // 4, 1),
            nn.SiLU(),
            nn.Conv2d(hidden // 4, 2 * hidden, 1),
            nn.Sigmoid(),
        )
        self.fuse = Conv(2 * hidden, channels, 1)
        self.gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: Tensor) -> Tensor:
        # A linear pointwise projection commutes with bilinear interpolation.
        reduced = F.interpolate(
            self.reduce(x), scale_factor=2, mode="bilinear", align_corners=False
        )
        reduced = F.silu(self.norm(reduced))
        reconstructed = F.interpolate(
            self.downsample(reduced), size=reduced.shape[-2:], mode="bilinear", align_corners=False
        )
        stable = self.stable(F.gelu(reduced * reconstructed))
        detail = self.detail(F.gelu(reduced - reconstructed))
        refined = self.refine(torch.cat((stable, detail), dim=1))
        edges = reduced + self.edge(reduced - F.avg_pool2d(reduced, 3, stride=1, padding=1))
        features = torch.cat((refined, edges), dim=1)
        skip = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return skip + self.gain * self.fuse(features * self.gate(features))


class LateralConcat(nn.Module):
    """Process the lateral feature without changing the main backbone path."""

    def __init__(self, lateral: nn.Module):
        super().__init__()
        self.lateral = lateral

    def forward(self, features: list[Tensor]) -> Tensor:
        top_down, lateral = features
        return torch.cat((top_down, self.lateral(lateral)), dim=1)


class CrissCrossAttention(nn.Module):
    """CUPID's pooled spatial gate with horizontal and vertical depthwise kernels."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.gate = nn.Sequential(
            Conv(in_channels, out_channels, 1, act=False),
            Conv(out_channels, out_channels, (1, 5), g=out_channels, act=False),
            Conv(out_channels, out_channels, (5, 1), g=out_channels, act=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        pooled = F.avg_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)
        return F.interpolate(self.gate(pooled), size=size, mode="nearest")


class CUPIDConv(nn.Module):
    """Generate a second set of channels cheaply, optionally with a spatial gate."""

    def __init__(self, in_channels: int, out_channels: int, *, attention: bool):
        super().__init__()
        hidden = out_channels // 2
        self.primary = Conv(in_channels, hidden, 1, act=nn.ReLU())
        kernel = 3 if attention else 5
        self.cheap = Conv(hidden, hidden, kernel, g=hidden, act=nn.ReLU())
        self.attention = CrissCrossAttention(in_channels, out_channels) if attention else None

    def forward(self, x: Tensor) -> Tensor:
        primary = self.primary(x)
        features = torch.cat((primary, self.cheap(primary)), dim=1)
        if self.attention is not None:
            features = features * self.attention(x, features.shape[-2:])
        return features


class CUPIDBlock(nn.Module):
    """Aggregate outputs from successive convolutions before channel projection."""

    def __init__(
        self,
        in_channels: int,
        hidden: int,
        out_channels: int,
        *,
        light: bool = False,
        shortcut: bool = False,
    ):
        super().__init__()
        if light:
            self.layers = nn.ModuleList(
                (
                    CUPIDConv(in_channels, hidden, attention=False),
                    CUPIDConv(hidden, hidden, attention=True),
                )
            )
        else:
            self.layers = nn.ModuleList(
                (
                    Conv(in_channels, hidden, 3, act=nn.ReLU()),
                    Conv(hidden, hidden, 3, act=nn.ReLU()),
                )
            )
        self.project = nn.Sequential(
            Conv(in_channels + 2 * hidden, out_channels // 2, 1, act=nn.ReLU()),
            Conv(out_channels // 2, out_channels, 1, act=nn.ReLU()),
        )
        self.shortcut = shortcut

    def forward(self, x: Tensor) -> Tensor:
        first = self.layers[0](x)
        fused = self.project(torch.cat((x, first, self.layers[1](first)), dim=1))
        return x + fused if self.shortcut else fused


class LiteASPP(nn.Module):
    """Three parallel depthwise-separable atrous branches on a reduced P5 map."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        hidden = in_channels // 4
        self.reduce = Conv(in_channels, hidden, 1)
        self.branches = nn.ModuleList(
            nn.Sequential(Conv(hidden, hidden, 3, g=hidden, d=dilation), Conv(hidden, hidden, 1))
            for dilation in (1, 2, 3)
        )
        self.project = Conv(3 * hidden, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        reduced = self.reduce(x)
        return self.project(torch.cat([branch(reduced) for branch in self.branches], dim=1))


def _route(module: nn.Module, index: int, source: int | list[int] = -1) -> nn.Module:
    module.i = index
    module.f = source
    module.type = type(module).__name__
    module.np = sum(parameter.numel() for parameter in module.parameters())
    return module


def _load_native_weights(model: DetectionModel, pretrained: Path) -> dict:
    if not pretrained.is_file():
        raise FileNotFoundError(f"Missing YOLO26 pretrained checkpoint: {pretrained}")
    source, _ = load_checkpoint(pretrained, device=torch.device("cpu"), fuse=False)
    source_head = source.model[-1] if isinstance(source, DetectionModel) else None
    if (
        not isinstance(source_head, Detect)
        or getattr(source_head, "one2one_cv2", None) is None
        or source_head.reg_max != 1
        or source.yaml.get("scale") != model.yaml["scale"]
    ):
        raise ValueError(
            f"Expected an unfused YOLO26{model.yaml['scale']} checkpoint: {pretrained}"
        )

    compatible = model.state_dict()
    accepted = {
        key: value
        for key, value in source.state_dict().items()
        if key in compatible and value.shape == compatible[key].shape
    }
    if not accepted or source_head.cv2 is None:
        raise ValueError(f"Checkpoint lacks compatible YOLO26 tensors: {pretrained}")
    model.load_state_dict(accepted, strict=False)
    return {
        "source": str(pretrained),
        "tensors_loaded": len(accepted),
        "loaded_by_layer": dict(Counter(key.split(".")[1] for key in accepted)),
        "native_tensors_initialized": sorted(set(compatible) - set(accepted)),
    }


def _adapt_teacher(model: DetectionModel) -> None:
    layers = model.model
    p4_channels = layers[6].cv2.conv.out_channels
    p5_channels = layers[10].cv2.conv.out_channels
    top_down_channels = layers[13].cv2.conv.out_channels
    layers[10] = _route(nn.Sequential(layers[10], GFIM(p5_channels)), 10)
    layers[12] = _route(LateralConcat(DSEM(p4_channels)), 12, layers[12].f)
    layers[14] = _route(DFEM(top_down_channels), 14)


def _adapt_student(model: DetectionModel) -> None:
    layers = model.model
    backbone = [
        HGStem(3, 8, 16),
        CUPIDBlock(16, 16, 32),
        Conv(32, 32, 3, s=2, g=32, act=False),
        CUPIDBlock(32, 24, 128),
        Conv(128, 128, 3, s=2, g=128, act=False),
        nn.Sequential(
            CUPIDBlock(128, 48, 256, light=True),
            CUPIDBlock(256, 48, 256, light=True, shortcut=True),
            CUPIDBlock(256, 48, 256, light=True, shortcut=True),
        ),
        Conv(256, 256, 3, s=2, g=256, act=False),
        CUPIDBlock(256, 96, 512, light=True),
        LiteASPP(512, 256),
    ]

    # Map native P3/P4/P5 indices and keep every native neck/head stage in order.
    offset = len(backbone) - 11
    mapping = {-1: -1, 4: 3, 6: 5, 10: 8, **{i: i + offset for i in range(11, len(layers))}}
    graph = [_route(layer, index) for index, layer in enumerate(backbone)]
    for old_index in range(11, len(layers)):
        layer = layers[old_index]
        source = mapping[layer.f] if isinstance(layer.f, int) else [mapping[i] for i in layer.f]
        if old_index == 12:
            layer = LateralConcat(Conv(256, 128, 1))
        graph.append(_route(layer, mapping[old_index], source))

    model.model = nn.Sequential(*graph)
    model.save = sorted(mapping[index] for index in model.save)


def build_model(
    architecture: str, num_classes: int, pretrained: Path | None = None
) -> DetectionModel:
    """Build a runnable end-to-end detection graph, optionally fine-tuning the Teacher."""
    if architecture not in ("teacher", "student"):
        raise ValueError(f"Unknown YOLO26 architecture: {architecture}")
    if num_classes < 1:
        raise ValueError("num_classes must be positive")
    if architecture == "student" and pretrained is not None:
        raise ValueError("The CUPID Student starts from scratch or a Student run checkpoint")

    scale = "l" if architecture == "teacher" else "n"
    with torch.no_grad():
        model = DetectionModel(
            yaml_model_load(f"yolo26{scale}.yaml"), nc=num_classes, verbose=False
        )
    model.end2end = True
    if pretrained is not None:
        model.pretrained_report = _load_native_weights(model, Path(pretrained))
    else:
        model.pretrained_report = {"source": None, "tensors_loaded": 0}

    if architecture == "teacher":
        _adapt_teacher(model)
        model.pretrained_report["new_modules"] = ["DSEM", "GFIM", "DFEM"]
    else:
        _adapt_student(model)
        model.pretrained_report["new_modules"] = ["CUPID backbone", "LiteASPP", "P4 projection"]
    initialize_weights(model)
    model.args = get_cfg()
    return model
