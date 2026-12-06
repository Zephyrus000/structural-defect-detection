"""Run the MLOps evaluate stage."""

from pathlib import Path

from structural_defect_detection.mlops.evaluate import main as main

if __name__ == "__main__":
    main(default_root=Path(__file__).resolve().parents[2])
