# Bounding-box detection

This package prepares CUBIT-Det, trains Torchvision Faster R-CNN detectors, and evaluates and exports bounding-box predictions.

| Module | Responsibility |
| --- | --- |
| [cli.py](cli.py) | Register and dispatch `sdd detect` actions |
| [config.py](config.py) | Detection data, model, training, and distillation settings |
| [data.py](data.py) | Release audit, prepared COCO annotations, datasets, and loaders |
| [engine.py](engine.py) | Training, checkpoint loading, and COCO evaluation |
| [models.py](models.py) | Detector construction and response distillation losses |

Point the [detection configuration](../../../configs/detection/) at a local release or supply a machine profile.

```bash
sdd detect audit --config configs/detection/cubit_det_student.yaml
sdd detect prepare --config configs/detection/cubit_det_student.yaml
sdd detect validate --config configs/detection/cubit_det_student.yaml
sdd detect train --config configs/detection/cubit_det_student.yaml --dry-run
sdd detect evaluate --help
sdd detect predict --help
```

Prediction JSON uses original-image `xyxy` coordinates and one-based class IDs. ID zero is reserved for background.
