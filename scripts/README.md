# Command launchers

Run these commands from the repository root after installing the Python package. The Python launchers import the implementations from the [research workflows](../src/structural_defect_detection/workflows/README.md) and [MLOps stages](../src/structural_defect_detection/mlops/README.md). Use `--help` on an individual command for its inputs and defaults.

| PowerShell queue | Responsibility |
| --- | --- |
| [queue_cubit_roi_hybrid.ps1](queue_cubit_roi_hybrid.ps1) | Wait for a recorded YOLO run and start the Hybrid teacher |
| [queue_cubit_roi_kd.ps1](queue_cubit_roi_kd.ps1) | Select ROI teachers, populate the cache, and start student distillation |
| [queue_cubit_3class.ps1](queue_cubit_3class.ps1) | Check or run the three-class Hybrid, cache, and student stages |

Pass `-Job`, `-Python`, or the configuration and run arguments to point a queue at a different environment. Choose a Python interpreter with the `research` extra for Ultralytics operations. The three-class queue accepts `-CheckOnly` to inspect recorded state without starting training.
