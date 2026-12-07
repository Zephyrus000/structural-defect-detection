# Structural Defect Detection

Structural Defect Detection identifies visible defects in inspection images. Its research code trains models that draw bounding boxes around defects or mark the affected pixels. The AeroInspect web console uses trained models to review photos, sampled video frames, and frames from the browser's camera.

The serving detector recognizes **crack**, **spalling**, and **moisture**. Each box carries a class and confidence score. A segmentation mask shows which pixels the model assigns to the defect. The console displays the results on the source image, with a separate crop view for live inspection.

## Technology stack

| Area | Technology and role |
| --- | --- |
| Research runtime | Python 3.14, PyTorch 2.11, and Torchvision 0.26 for model training and evaluation. [Package configuration](pyproject.toml) |
| Detection and segmentation | Torchvision Faster R-CNN for CUBIT-Det research, custom CNN and CNN–Swin models for semantic segmentation, and Ultralytics YOLO11 models for the inspection service and region experiments. [Detection code](src/structural_defect_detection/detection/README.md) · [Segmentation models](src/structural_defect_detection/models/README.md) |
| Data, metrics, and losses | NumPy and Pillow for image and mask data, pycocotools for COCO annotations and metrics, SciPy for statistical analysis, and GUDHI for the optional persistent-homology loss. [Data adapters](src/structural_defect_detection/data/README.md) · [Losses](src/structural_defect_detection/losses/README.md) |
| Inference service | FastAPI and Uvicorn serve the console and accept multipart image uploads. Ultralytics and PyTorch load the configured checkpoints. OpenCV resizes crops and encodes result images. [Backend dependencies](backend/requirements.txt) · [Backend settings](backend/config.yaml) |
| Browser console | HTML, CSS, and JavaScript handle media capture, canvas overlays, and the simulated flight. IndexedDB stores local review decisions for simulated detections. [Console modules](web/uav/README.md) |
| Training operations and deployment | YAML defines experiments and runtime settings. DVC and GitHub Actions run the CiF smoke and retraining workflows. Docker Compose defines a CPU serving profile. [Experiment settings](configs/README.md) · [DVC workflow](dvc.yaml) · [CPU serving profile](deploy/compose.live-camera.yaml) |

## Research pipeline from labels to checkpoints

1. **Prepare the data.** The bounding-box workflow audits CUBIT-Det and prepares COCO-style annotations. The segmentation workflow turns datasets such as CUBIT-InSeg and CiF into CSV manifests with image paths, mask paths, and split assignments. The loader builds an RGB image, a semantic target, and a valid-pixel mask for each sample. Manifest validation checks for leakage between splits. [Detection data workflow](src/structural_defect_detection/detection/README.md) · [Segmentation data workflow](src/structural_defect_detection/data/README.md)
2. **Train the model.** The `sdd detect` commands train Faster R-CNN detector variants. The `sdd train` command runs a CNN or CNN–Swin segmentation experiment from YAML. Depending on the configuration, segmentation training can add clDice, Euler, or persistent-homology loss to the pixel loss to account for the shape and connectivity of cracks. A run saves its resolved configuration, data report, training history, and best and last checkpoints. [Experiment runner](src/structural_defect_detection/experiments/README.md) · [Loss options](src/structural_defect_detection/losses/README.md)
3. **Evaluate and export predictions.** Detector evaluation reports COCO average precision and can export boxes in original-image coordinates. Segmentation evaluation reports Dice, intersection over union, precision, recall, and a connected-component error that helps measure whether predicted cracks break apart or merge. The segmentation prediction command can export masks, overlays, and region records. [Detector evaluation](src/structural_defect_detection/detection/engine.py) · [Segmentation metrics](src/structural_defect_detection/evaluation.py) · [Prediction code](src/structural_defect_detection/inference.py)

Region-of-interest (ROI) experiments use detector crops as segmentation inputs, matching the type of input the inspection service uses. The research scripts can train a YOLO segmenter on the crops and rank YOLO and hybrid teachers on full frames. Knowledge distillation trains a compact CNN student with teacher predictions as extra supervision. The FastAPI service loads a YOLO detector checkpoint and the segmenter weights specified in its own YAML. [ROI and teacher workflows](src/structural_defect_detection/workflows/README.md) · [Serving model loader](backend/inspect_api/models.py)

## Inspection pipeline from frame to overlay

FastAPI serves AeroInspect at `/uav/`. **Inspect media** accepts JPEG and PNG images and samples frames from MP4 or WebM clips the browser can decode. **Live inspection** captures JPEG frames from the browser's camera over localhost or HTTPS. It waits for each response before sending another frame. **Simulated flight** and the building view use bundled sample data. [Console behavior](web/uav/README.md)

```mermaid
flowchart TD
    A["Photo or sampled video frame"] --> C["POST /api/v1/inspect"]
    B["Browser camera frame"] --> D["POST /api/v1/inspect/live"]
    C --> E["Decode image and detect defects with YOLO"]
    D --> E
    E --> F["Crop eligible boxes and segment each region"]
    F --> G["Map masks back to image coordinates"]
    G --> H["Media view: boxes and full-frame crack overlay"]
    G --> I["Live view: boxes and available masks for each crop"]
```

The service expands eligible boxes to include surrounding pixels, then resizes and pads each crop to fit the segmenter input. The default ROI input is 512 × 512 pixels. The service removes the padding and maps each mask back to its original crop. It combines crack masks into one full-frame overlay when crack pixels are present. [Inspection pipeline](backend/inspect_api/pipeline.py) · [ROI settings](backend/config.yaml)

The media endpoint returns boxes for all detected classes and segments cracks. It keeps recent results in memory so the browser can fetch the image and crack mask by ID. The live endpoint returns masks inline for classes supported by the loaded segmenter. With the configured three-class YOLO segmenter, this includes crack, spalling, and moisture. [API routes and response behavior](backend/README.md)

## Model serving and monitoring

The local server loads weights from `backend/models/` at startup. The default quality preset uses YOLO for detection and segmentation. The fast preset uses the same detector and a CNN crack segmenter that requires its own weights and resolved model configuration. `GET /api/v1/health` reports which presets are ready and lists loading errors. The CPU Docker profile mounts the model directory read-only and uses the existing `sdd-pi3-yolo:amd64` base image. [Local setup and checkpoints](README.md#serve-the-inspection-console-locally) · [CPU container setup](deploy/Dockerfile.live-camera)

DVC runs `prepare_data`, `train`, `evaluate`, and `monitor` on a separate CiF workflow. The default smoke run uses two training crops and one validation crop, so its scores describe that sample. The monitor compares saved data statistics and validation Dice with a baseline and flags drift or a drop in Dice for retraining. The inspection service reads its checkpoints from the backend configuration described above. [MLOps stages](src/structural_defect_detection/mlops/README.md) · [Smoke settings](params.yaml) · [Retraining workflow](.github/workflows/retrain-on-push.yml)
