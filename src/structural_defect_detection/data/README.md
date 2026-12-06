# Segmentation data

Dataset adapters produce portable CSV manifests. A training sample uses RGB imagery, a semantic target, and a validity mask. Paths in a manifest are relative to its dataset root.

| Module | Responsibility |
| --- | --- |
| [adapters.py](adapters.py) | Adapter interface and manifest builders for paired folders and DeepCrack |
| [cubit.py](cubit.py) | CUBIT COCO ingestion and polygon or RLE mask decoding |
| [cubit_yolo.py](cubit_yolo.py) | YOLO polygon layout parsing and CUBIT-InSeg mask preparation |
| [dataset.py](dataset.py) | PyTorch samples, augmentation, collation, and loading |
| [manifest.py](manifest.py) | CSV I/O, class masks, verified paths, hashing, and split leakage checks |
| [probe.py](probe.py) | Bounded real samples for dry runs and profiling |
| [yolo_cache.py](yolo_cache.py) | Teacher cache identity and cached score-map loading |

Start with `sdd data prepare --help`. The CUBIT adapter also takes a dataset layout from [configs/datasets](../../../configs/datasets/). Validate an existing manifest before training with `sdd data validate --config <experiment.yaml>`.
