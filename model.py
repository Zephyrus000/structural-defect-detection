"""Run the Studio 7 experiment and export its report."""

from pathlib import Path

from structural_defect_detection.experiments.reporting import main as main
from structural_defect_detection.experiments.reporting import write_results as write_results

if __name__ == "__main__":
    main(default_config=Path(__file__).resolve().parent / "configs/experiments/studio7_smoke.yaml")
