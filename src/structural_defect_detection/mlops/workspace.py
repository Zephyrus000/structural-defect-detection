"""Paths, parameters, and logging shared by the MLOps stages."""

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Workspace:
    """Resolve stage inputs and outputs inside an explicitly selected workspace."""

    root: Path
    params_file: Path = Path("params.yaml")

    @property
    def artifacts(self) -> Path:
        """Return the directory for model, data, metrics, and metadata artifacts."""
        return self.root / "artifacts"

    @property
    def reports(self) -> Path:
        """Return the directory for human-readable stage reports."""
        return self.root / "reports"

    def load_params(self) -> dict:
        """Read the pipeline settings from the selected YAML file."""
        path = self.root / self.params_file
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError(f"Pipeline parameters must be a mapping: {path}")
        return value

    def logger(self, name: str, filename: str, *, console: bool = True) -> logging.Logger:
        """Reuse the file and console handlers for this stage and workspace."""
        path = (self.root / "logs" / filename).resolve()
        logger = logging.getLogger(f"structural_defect_detection.mlops.{name}:{path}")
        if not logger.handlers:
            path.parent.mkdir(parents=True, exist_ok=True)
            logger.setLevel(logging.INFO)
            logger.propagate = False
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            if console:
                stream_handler = logging.StreamHandler(sys.stdout)
                stream_handler.setFormatter(formatter)
                logger.addHandler(stream_handler)
        return logger


def stage_parser(description: str, default_root: Path | None = None) -> argparse.ArgumentParser:
    """Build the common command arguments for standalone and DVC stage runners."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=default_root or Path.cwd())
    parser.add_argument("--params", type=Path, default=Path("params.yaml"))
    return parser
