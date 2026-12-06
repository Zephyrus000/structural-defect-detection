# Research workflows

These modules implement the commands in `scripts/`. You can also run them with `python -m structural_defect_detection.workflows.<module> --help`. Install the `research` extra for data ingestion, reports, and Ultralytics. Moisture experiments require a SAM 2.1 installation and compatible CUDA BF16 device.

| Module | Responsibility |
| --- | --- |
| [prepare_cif.py](prepare_cif.py) | Prepare reproducible smoke crops and provenance from the public CiF tiles |
| [prepare_training_data.py](prepare_training_data.py) | Build full CUBIT-InSeg and CiF manifests, masks, and data audits |
| [download_cubit_det.py](download_cubit_det.py) | Resume and verify CUBIT-Det release downloads and extract supported archives |
| [eda_cubit_inseg.py](eda_cubit_inseg.py) | Audit polygons, duplicates, split balance, and create EDA figures |
| [label_counts.py](label_counts.py) | Count per-class YOLO annotation lines in a selected folder |
| [prepare_cubit_3class_manifests.py](prepare_cubit_3class_manifests.py) | Build deduplicated multi-source manifests for three-class experiments |
| [prepare_cubit_spalling_rois.py](prepare_cubit_spalling_rois.py) | Convert reviewed spalling polygons into masks and paired ROI manifests |
| [sam.py](sam.py) | Resolve shared SAM device, model configuration, and weights |
| [label_cubit_moisture_sam.py](label_cubit_moisture_sam.py) | Propose moisture masks using bounding-box prompts and export review artifacts |
| [filter_cubit_moisture_sam.py](filter_cubit_moisture_sam.py) | Retain moisture annotations that meet mask agreement and score thresholds |
| [train_cubit_roi_seg.py](train_cubit_roi_seg.py) | Build detector-crop ROI data and train the configured YOLO ROI segmenter |
| [select_cubit_roi_teachers.py](select_cubit_roi_teachers.py) | Rank YOLO and Hybrid checkpoints on original frames and write the selected KD config |
| [cache_yolo_teacher.py](cache_yolo_teacher.py) | Build fingerprinted YOLO score maps for distillation |

For ROI training, `--profile` selects an Ultralytics YAML and `--dataset-root` and `--manifest` select the source data. Teacher selection gets its geometry and detector thresholds from the job audit. For SAM workflows, set `--checkpoint`, `--model-config`, and `--device` to use a different model or device.
