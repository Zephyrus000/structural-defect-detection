"""Run the MLOps monitor stage."""

from pathlib import Path

from structural_defect_detection.mlops.monitor import check_data_quality as check_data_quality
from structural_defect_detection.mlops.monitor import detect_data_drift as detect_data_drift
from structural_defect_detection.mlops.monitor import main as main

if __name__ == "__main__":
    main(default_root=Path(__file__).resolve().parents[2])
