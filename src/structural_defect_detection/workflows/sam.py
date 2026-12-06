"""Checkpoint and device settings shared by the moisture-labeling workflows."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

DEFAULT_CACHE = Path(".cache/sam21_moisture")
DEFAULT_CHECKPOINT = "sam2.1_hiera_large.pt"
DEFAULT_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


@dataclass(frozen=True)
class SamSettings:
    """Load a SAM predictor using explicit local paths and a BF16 CUDA device."""

    cache: Path
    checkpoint: Path
    config: str
    device: str
    threads: int

    def load_predictor(self):
        """Load SAM 2.1 with postprocessing disabled for reproducible masks."""
        if not torch.cuda.is_available() or not self.device.startswith("cuda"):
            raise RuntimeError("SAM 2.1 inference requires CUDA with BF16")
        torch.cuda.set_device(self.device)
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("SAM 2.1 inference requires CUDA with BF16")
        for path in (self.cache / "sam2", self.cache / "deps"):
            value = str(path.resolve())
            if path.is_dir() and value not in sys.path:
                sys.path.append(value)
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        torch.set_num_threads(self.threads)
        return SAM2ImagePredictor(
            build_sam2(self.config, str(self.checkpoint), device=self.device, apply_postprocessing=False)
        )


def add_sam_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the common SAM runtime and checkpoint arguments."""
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-config", default=DEFAULT_CONFIG)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path)


def sam_settings(args: argparse.Namespace) -> SamSettings:
    """Resolve the selected SAM inputs and use the local cache as the fallback."""
    cache = args.cache.resolve()
    return SamSettings(
        cache, (args.checkpoint or cache / DEFAULT_CHECKPOINT).resolve(),
        args.model_config, args.device, args.threads,
    )
