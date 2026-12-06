"""Run the MLOps preprocess new data stage."""

from pathlib import Path

from structural_defect_detection.mlops.preprocess_new_data import (
    compute_sample_stats as compute_sample_stats,
)
from structural_defect_detection.mlops.preprocess_new_data import main as main

if __name__ == "__main__":
    main(default_root=Path(__file__).resolve().parents[2])
