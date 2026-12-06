# MLOps stages

The DVC pipeline calls these same modules through the launchers in `scripts/mlops/`. Each stage can run directly through Python and accepts `--root` and `--params`. Paths configured in the parameter file resolve against the workspace root.

| Module | Inputs and outputs |
| --- | --- |
| [workspace.py](workspace.py) | Load pipeline YAML and share workspace paths and log handlers |
| [preprocess_new_data.py](preprocess_new_data.py) | Prepare or reuse a CiF manifest, merge incoming CSV rows, and publish data statistics |
| [train.py](train.py) | Train against the processed manifest and export the best checkpoint, history, and metadata |
| [evaluate.py](evaluate.py) | Read the trained artifacts and write performance JSON and HTML |
| [monitor.py](monitor.py) | Check data quality and drift, compare performance with the baseline, and write the retrain flag |

```bash
python -m structural_defect_detection.mlops.preprocess_new_data --root . --params params.yaml
python -m structural_defect_detection.mlops.train --root .
python -m structural_defect_detection.mlops.evaluate --root .
python -m structural_defect_detection.mlops.monitor --root .
```

The defaults are in [params.yaml](../../../params.yaml). If you change the crop or topology-window size for a new CiF dataset, align the training experiment YAML with those dimensions. Use `--archive` on the preparation stage to move processed input CSV files into the workspace archive. DVC users can run `dvc repro` after installing DVC and preparing any configured remote access.
