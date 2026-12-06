# Presentation and demo brief

## About your project

- **Structural Defect Detection** helps reviewers locate visible defects in high-resolution infrastructure imagery. The project focuses on cracks, spalling, and moisture.
- The demo accepts an image or sampled video frames. A YOLO11n detector proposes boxes. The backend crops each selected region, segments the crack, and maps the mask back to the source image for an overlay.
- The repository also contains an experimental three-class ROI segmenter and a lightweight CNN student trained through knowledge distillation.

Upload a façade image, run inspection, and show the defect boxes and confidence. Toggle the crack mask overlay. For video, open a sampled frame in **Inspect media** and show the corresponding overlay. The **Live inspection** and **Building analysis** tabs use simulated data. [Web app and API setup](backend/README.md#chạy) · [Inference presets](backend/inspect_api/pipeline.py)

## Team introduction and contribution

Git history records the contributions below. Use the team's own roster for presentation names, student IDs, and work outside the repository.

| Name or Git author | Contribution recorded in Git |
|---|---|
| Le Duc Anh | CNN–Swin segmentation framework, real-data checks, and CUBIT-InSeg exploratory analysis |
| Nguyen Van Tuan Kiet | MLOps preprocessing, evaluation, drift monitoring, tests, and DVC/DagsHub workflow |
| `Zephyrus000` | CUBIT detection, ROI segmentation, three-class distillation pipeline, and photo/video inspection UI updates |
| `odmiefnf` | Web interface and FastAPI inference backend, including backend tests |
| Gia Khánh | Initial repository commit |

The table follows commits `5968a42` and `4420bff`, `3ce34ff` and `c75531b`, `9061f7a` and `428f513`, `308e873` and `436e3c8`, and `0adcc15`. [Repository commit history](https://github.com/Zephyrus000/structural-defect-detection/commits/main/)

## Dataset

| Dataset | Image count in the local release | Annotations | Used for |
|---|---:|---|---|
| CUBIT-Det | 5,527 | 16,789 valid bounding boxes across crack, spalling, and moisture | Training the defect detector and prompting moisture masks |
| CUBIT-InSeg | 6,996 | Polygon masks for crack and spalling | Training and evaluating segmentation |

CUBIT-Det includes building, pavement, and bridge imagery. The CUBIT-InSeg release used by the team includes original frames at 4,500 × 3,000, 3,000 × 4,500, and 4,800 × 3,200. [CUBIT-Det](https://github.com/BenyunZhao/CUBIT) · [Local CUBIT-Det audit](.cache/cubit-det-audit/REPORT.md) · [CUBIT-InSeg paper](https://www.sciencedirect.com/science/article/pii/S0926580526002219) · [Local CUBIT-InSeg inventory](reports/cubit_eda_2026-10-25/eda_summary.json)

### Moisture pseudo-labels with SAM 2.1 and SAM 3

- CUBIT-Det provides **1,010 valid moisture boxes**, while CUBIT-InSeg provides pixel masks for two other classes. We used the original CUBIT-Det moisture boxes to crop regions and prompt **SAM 2.1 Large** for draft masks.
- We used **SAM 3** through Roboflow to retry rejected masks. One retry strategy chose points inside dark regions after closing small gaps in their boundaries. We checked that the proposed mask stayed stable when we changed the box prompt.
- After automatic quality checks and a visual review of **53 validation and test masks**, the prepared moisture dataset contained **516 train, 55 validation, and 204 test ROI pairs**. These are pseudo-masks with some human-reviewed previews.

[Meta SAM 2.1](https://github.com/facebookresearch/sam2) · [Meta SAM 3](https://github.com/facebookresearch/sam3) · [Prompt comparison image](.cache/sam21_moisture/sam3_closed_contour_pilot/preview.png) · [Train audit](.cache/sam21_moisture/auto_qc_roi_512_with_contours/summary.json) · [Validation and test review](.cache/sam21_moisture/auto_qc_roi_512_holdout_reviewed/summary.json)

## GitHub workflow of activities

- Team members contribute through Git commits and maintain YAML experiment configurations, data audit reports, and runbooks. The detection, ROI training, and three-class KD changes are visible in the repository history.
- **Train ML Model** runs on configured pushes, pull requests to `main`, and manual dispatch. It installs CPU PyTorch, prepares a small CIF sample, checks the training pipeline, and uploads the checkpoint and metrics as GitHub Actions artifacts.
- **Auto Retrain & Monitor MLOps Pipeline** runs on relevant changes, a schedule, or manual dispatch. It retrieves DVC artifacts from DagsHub, checks for drift or incoming data, and can run retraining and publish updated reports.
- The CUBIT GPU experiments run separately on RTX 3060. The local three-class queue schedules YOLO11n-seg, Hybrid training, YOLO cache generation, and student distillation in that order.

[Train workflow](.github/workflows/train.yml) · [MLOps workflow](.github/workflows/retrain-on-push.yml) · [Local experiment queue](scripts/queue_cubit_3class.ps1)

## ML/DL models utilised

- **YOLO11n-det** localizes crack, spalling, and moisture. At epoch 150 on CUBIT-Det validation, it logged **78.57% box AP50**, **51.17% box AP50–95**, and **73.00% box recall**. [Detector results](.cache/cubit-det-yolo11n-960-bf16/results.csv)
- **Hybrid CNN–SwinT** uses a CNN encoder, Swin blocks, and a decoder with multiscale skip connections. The full-image crack experiment used Dice, Focal, clDice, and Euler Characteristic Curve losses. [Model code](src/structural_defect_detection/models/hybrid.py) · [Full-image experiment config](.cache/runs_3060/cubit-hybrid-cldice-ecc-stride8-crop-e200-b128-m32-w8-20261119-013116/resolved.yaml)
- **YOLO11n-seg and CNN depthwise student** are the segmentation alternatives in the ROI pipeline. In the three-class training setup, the CNN student receives distillation signals from the Hybrid teacher and cached YOLO masks by class. [Multi-teacher config](configs/experiments/cubit_cnn_depthwise_3class_roi_multi_teacher_kd.yaml)

### Evidence A. Segment a high-resolution image

The Hybrid scanned the entire image as overlapping **256 × 256 tiles** with 32 pixels of overlap. It stitched the predictions into the original-resolution mask. Scores below refer to crack masks and average over source images.

| CUBIT-InSeg crack split | Source images | Dice | IoU | Recall |
|---|---:|---:|---:|---:|
| Validation | 299 | **68.42%** | 53.33% | 78.57% |
| Test | 317 | **66.81%** | 51.54% | 77.80% |

Show the **4,500 × 3,000** output for `CR1_1003.JPG` and zoom in on a crack. [Mask overlay](.cache/runs_3060/cubit-hybrid-cldice-ecc-stride8-crop-e200-b128-m32-w8-20261119-013116/test/predictions/17f2fd9a1cc6b0a64292_overlay.png) · [Validation evidence](.cache/runs_3060/cubit-hybrid-cldice-ecc-stride8-crop-e200-b128-m32-w8-20261119-013116/best/validation_metrics.json) · [Test evidence](.cache/runs_3060/cubit-hybrid-cldice-ecc-stride8-crop-e200-b128-m32-w8-20261119-013116/test/test_metrics.json)

### Evidence B. Detect, crop, segment, and stitch

The detector runs first. We crop the padded boxes from the source image, segment each crop, and stitch the predictions back into source coordinates. In the **317-image CUBIT-InSeg crack test**, padded boxes covered **93.19% of annotated crack pixels on average**. Coverage measures how much crack was inside the boxes before segmentation.

| Segmenter after the same detector | Whole-image Dice | Whole-image recall | Mean pipeline latency | Throughput |
|---|---:|---:|---:|---:|
| Hybrid CNN–SwinT, earlier crack checkpoint | 15.91% | 45.78% | 166.1 ms/image | 6.02 images/s |
| YOLO11n-seg, earlier crack checkpoint | **30.91%** | **70.58%** | 194.8 ms/image | 5.13 images/s |
| CNN student, multi-teacher KD, earlier crack checkpoint | 14.61% | 46.73% | **138.7 ms/image** | **7.21 images/s** |

We measured this benchmark in FP32 on an RTX 3060. The detector used 960-pixel inputs and the segmenter used batches of eight 256-pixel crops. Latency covers detection, crop preparation, segmentation, and stitching. It excludes disk decoding and metric scoring. The web demo samples video frames separately. [Matched ROI benchmark](.cache/segmentation-roi-selection/all_four_at_960/detector_960_summary.json)

We fine-tuned models on detector crops to address the shift from tiled training to ROI inference. In a **64-image validation pilot** with 512-pixel crops, the Hybrid's whole-image Dice rose from **29.25% to 50.53%**. [ROI fine-tuning pilot](.cache/segmentation-roi-selection/cubit_roi_pilot/hybrid_pilot_validation_summary.json)

The three-class ROI Hybrid reached **88.15% macro Dice** on validation at epoch 52. The three scores were **86.07% crack**, **95.61% spalling**, and **82.77% moisture**. Those figures measure masks on prepared crops. The moisture result uses 55 ROI pseudo-mask references. [Three-class training history](.cache/cubit_seg_roi_3class/runs/hybrid_roi_3class_512_e100/history.json)

## Future work

- Create a human-annotated moisture evaluation set, including dry surfaces and detector false positives. Measure false positives as well as mask overlap.
- Evaluate the finished three-class Hybrid and distilled student end to end on the same held-out images, using the same detector and ROI settings. Report per-class Dice and recall together with latency.
- Reduce moisture mask fragmentation before training an instance segmenter. Evaluate recall for annotated moisture regions as well as instance AP.
- Benchmark the deployed web pipeline on representative hardware and lighting, including image decoding, API transfer, and overlay rendering.
