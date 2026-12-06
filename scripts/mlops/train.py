"""Run the MLOps train stage."""

from pathlib import Path

from structural_defect_detection.mlops.train import main as main

if __name__ == "__main__":
    main(default_root=Path(__file__).resolve().parents[2])
