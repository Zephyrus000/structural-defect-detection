# Structural Defect Detection package

The Python package contains the reusable training, evaluation, dataset, and research APIs. `sdd` and `python -m structural_defect_detection` run the same CLI.

| Module | Responsibility |
| --- | --- |
| [cli.py](cli.py) | Command parsing and delegation for segmentation, sweeps, diagnostics, and detection |
| [config.py](config.py) | Typed settings, inherited YAML, machine overrides, and stable experiment identity |
| [engine.py](engine.py) | `Trainer`, checkpoint state, and optimizer steps for segmentation |
| [evaluation.py](evaluation.py) | Pixel and topology metrics and split-level evaluation |
| [inference.py](inference.py) | Full-frame and tiled logits, and prediction artifact export |
| [profiling.py](profiling.py) | Forward-pass timing and memory reporting on real samples |
| [roi.py](roi.py) | Clipped crop bounds, letterbox geometry, and score restoration for training and serving |
| [runtime.py](runtime.py) | Nonblocking per-device CUDA locks shared by training and workflow commands |
| [utils.py](utils.py) | Artifact writes, hashing, reproducibility, and runtime metadata |
| [verification.py](verification.py) | Real-data preflight checks and dry-run evidence |
| [data](data/README.md) | Manifests, adapters, and data loaders |
| [detection](detection/README.md) | Bounding-box detector training and evaluation |
| [experiments](experiments/README.md) | Experiment execution, sweep planning, and reporting |
| [losses](losses/README.md) | Segmentation, topology, and distillation objectives |
| [models](models/README.md) | CNN and CNN–Swin segmentation models |
| [mlops](mlops/README.md) | Data, training, evaluation, and monitoring stages |
| [workflows](workflows/README.md) | Research data and model preparation commands |

```python
from structural_defect_detection.config import ConfigLoader
from structural_defect_detection.experiments import ExperimentRunner

config = ConfigLoader.load("configs/experiments/studio7_smoke.yaml")
result = ExperimentRunner(config).run(run_id="example")
```

The example requires a prepared CiF manifest. See the [root quickstart](../../README.md#run-a-smoke-experiment).
