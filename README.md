# Structural Defect Detection

Research code for detecting structural defects in inspection imagery. Train and evaluate bounding-box detectors on CUBIT-Det, train segmentation models for crack and other defect masks, or serve detector and segmenter checkpoints through the UAV inspection console.

## Install

Use Python 3.14 and run the commands from the repository root. For GPU training, install the matching PyTorch and torchvision CUDA wheels before installing the project.

```bash
git clone https://github.com/Zephyrus000/structural-defect-detection.git
cd structural-defect-detection
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in PowerShell.

```bash
python -m pip install -e ".[dev,research]"
sdd doctor --device cpu
```

The core package provides the `sdd` CLI. The `research` extra adds the tools for reports, dataset ingestion, and YOLO teacher workflows.

## Run a smoke experiment

The first command downloads a small annotated CiF sample and writes its manifest and provenance. The second trains the Studio 7 CNN–Swin configuration on CPU and writes a checkpoint, metrics, and training curves under `.cache/studio7/smoke/`.

```bash
python -m structural_defect_detection.workflows.prepare_cif
python model.py --run-id smoke
```

The default sample contains two training crops and one validation crop from the official tiled splits. Its metrics measure the smoke run on those samples. The data carries its own license and attribution. [IBM Research CiF dataset](https://huggingface.co/datasets/ibm-research/cif-dataset)

For full experiments, prepare the dataset and select an experiment YAML. Supply `--machine` to set local roots and runtime settings, and repeat `--set KEY=VALUE` to override a configuration value.

```bash
sdd data validate --config configs/experiments/cubit_cnn_no_ph.yaml
sdd train --config configs/experiments/cubit_cnn_no_ph.yaml --run-id cubit-baseline
sdd detect --help
```

See the [data module](src/structural_defect_detection/data/README.md) for dataset preparation and the [detection module](src/structural_defect_detection/detection/README.md) for bounding-box commands.

## Serve the inspection console

To run the models in Docker with a Raspberry Pi 3 CPU profile and serve the web console on the host, use the [local Pi 3 deployment](deploy/README.md). The deployment stores detections and reviews in SQLite.

Install the backend requirements and place trained checkpoints at the paths configured in `backend/config.yaml`. Point `SDD_BACKEND_CONFIG` to a different YAML file to use another deployment configuration.

```bash
python -m pip install -r backend/requirements.txt
python -m uvicorn inspect_api.app:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open the [inspection console](http://127.0.0.1:8000/uav/#inspect) or see the [backend setup and API](backend/README.md).

## Repository layout

| Path | Responsibility |
| --- | --- |
| [Python package](src/structural_defect_detection/README.md) | Configuration, training, inference, and evaluation APIs |
| [Research workflows](src/structural_defect_detection/workflows/README.md) | Dataset preparation, annotation, and teacher workflows |
| [MLOps stages](src/structural_defect_detection/mlops/README.md) | DVC data, training, evaluation, and monitoring tasks |
| [Configuration](configs/README.md) | Experiment, dataset, and machine YAML |
| [Scripts](scripts/README.md) | Command launchers and PowerShell training queues |
| [Backend](backend/README.md) | FastAPI model serving and result storage |
| [UAV console](web/uav/README.md) | Browser simulation, defect review, and media inspection |
| [Research documentation](docs/) | Design, validation, and experiments |

## Test and contribute

The core suite uses real CUBIT-InSeg fixtures. Place the release under `data/CUBIT-InSeg` or pass `--data-root` and `--data-layout` to pytest. Backend tests use model doubles.

```bash
python -m pip install -r backend/requirements.txt
python -m pytest tests backend/tests
python -m ruff check src tests backend scripts model.py label.py .github/scripts
```

When opening a pull request, include the configuration or command affected by the change and the checks you ran. Keep datasets, checkpoints, and machine-specific overrides outside Git.

## License

The source code uses the [MIT License](LICENSE). Dataset and checkpoint terms depend on their source.
