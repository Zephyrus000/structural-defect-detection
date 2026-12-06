# Configuration

| Path | Purpose |
| --- | --- |
| [base.yaml](base.yaml) | Base segmentation experiment defaults |
| [experiments/](experiments/) | Model, data sampling, loss, and training profiles |
| [datasets/](datasets/) | Release layouts, source roots, and ingestion examples |
| [machines/](machines/) | Local runtime, output, and source-root overrides |
| [detection/](detection/) | CUBIT-Det detector settings and machine profiles |
| [sweeps/](sweeps/) | Experiment grids and seeds |
| [ultralytics/](ultralytics/) | YOLO ROI training profiles |

An experiment can inherit one `base` YAML, resolved relative to that YAML. The CLI applies machine settings and then dotted `--set` overrides. Data and output roots in examples are relative to the repository working directory unless a machine profile supplies an absolute path. Use [params.yaml](../params.yaml) for DVC stage parameters and [backend/config.yaml](../backend/config.yaml) for web serving.
