# Training CUBIT-Det

Run these commands from the repository root in PowerShell with Python 3.14 and the existing PyTorch CUDA 13.0 environment.

The detection entry point is `sdd detect`. Teacher and student use torchvision Faster R-CNN, with ResNet-50 FPN and MobileNetV3-Large FPN backbones respectively. Both initialize from COCO weights, train convolutional layers and use frozen backbone BatchNorm. Pretrained files are cached in `.cache/detection_weights`.

## Download and audit

The source is the [author's CUBIT-Det folder](https://drive.google.com/drive/folders/1-20JAwuyyd1-Fbpa8f8jHUwtI5B0Frx5). The public release contains YOLO bounding boxes and official train/validation/test lists. [Dataset reference and CC BY 4.0 license](https://github.com/BenyunZhao/CUBIT)

```powershell
uv pip install --python .venv/Scripts/python.exe --target .cache/cubit-det-tools gdown==6.5.2
& .\.venv\Scripts\python.exe scripts/download_cubit_det.py
if ($LASTEXITCODE -ne 0) { throw "Download incomplete. Check data/CUBIT-Det/download_inventory.json and retry when the source is available." }

$sdd = ".\.venv\Scripts\sdd.exe"
$cfg = "configs/detection/cubit_det_teacher.yaml"
$machine = "configs/detection/machines/rtx3060.yaml"
& $sdd detect audit --config $cfg
& $sdd detect prepare --config $cfg
if ($LASTEXITCODE -ne 0) { throw "Fix dataset preparation before training." }
& $sdd detect validate --config $cfg
if ($LASTEXITCODE -ne 0) { throw "Dataset validation failed." }
```

Completed downloads are verified by SHA-256, ZIPs are CRC-checked and extracted beneath the dataset root. Rerunning resumes transfers. Google Drive download-quota failures are recorded in `download_inventory.json`; successfully downloaded files are retained.

The current downloaded labels have 3,980 train, 442 validation and 1,105 test images listed. The initial download encountered Google Drive quota errors for the image ZIPs. The audit records missing image IDs until the ZIPs become available. The author's older SharePoint mirror returned HTTP 404.

The configured class order is YOLO `0=crack`, `1=spalling`, `2=moisture`, following the published class order. The release folder has no class-name YAML. Verify this mapping against labeled image previews once images are available. The detector reserves ID 0 for background and uses IDs 1, 2, 3 for these classes.

Preparation checks image/label pairing, coordinates, dimensions and exact decoded-image leakage between official splits. Three supplied annotations have zero width; they are excluded and listed in `prepared/detection_v1/release_audit.json`. Original labels are preserved. Near-duplicate scenes and building-level separation require an additional dataset study.

Preparation writes COCO `instances_train.json`, `instances_validation.json`, `instances_test.json` plus a committed hash inventory under `prepared/detection_v1`. Validation verifies image hashes and manifest identity before training.

## Teacher, student baseline and distilled student

The RTX 3060 profile uses BF16 AMP for training and evaluation, 8 workers, micro-batch 2 and effective batch 8. Images preserve aspect ratio, with short edge 640 and long edge at most 1024. Horizontal flips transform boxes together with images and are deterministic per sample/epoch. Configs set 50 epochs, AdamW at 0.0001, cosine decay and early-stopping patience 10 on validation COCO mAP.

Run a no-update forward/backward check after preparing all three splits.

```powershell
& $sdd detect train --config $cfg --machine $machine --run-id cubit-det-teacher-probe --dry-run
if ($LASTEXITCODE -ne 0) { throw "Detection probe failed." }

& $sdd detect train --config $cfg --machine $machine --run-id cubit-det-teacher
if ($LASTEXITCODE -ne 0) { throw "Teacher failed. Resume from its last checkpoint." }

& $sdd detect train --config configs/detection/cubit_det_student.yaml --machine $machine --run-id cubit-det-student
if ($LASTEXITCODE -ne 0) { throw "Student baseline failed." }

& $sdd detect train --config configs/detection/cubit_det_student_kd.yaml --machine $machine --run-id cubit-det-student-kd
if ($LASTEXITCODE -ne 0) { throw "Distillation failed." }
```

Each run writes `resolved.yaml`, `environment.json`, `data_report.json`, `history.json`, `state.json`, `result.json` and atomic `checkpoints/best.pt` / `last.pt`. History records training and validation seconds separately. GPU training shares the existing per-device lock with segmentation jobs in this checkout.

Distillation adds `0.3 × (T² × KL + box loss)` with temperature 2. Teacher and student process the same normalized/resized images. Ground-truth boxes and student proposals supply up to 128 shared ROIs per image. Teacher ROI class probabilities supervise student logits, including background. Teacher box regression supervises the teacher's foreground class when confidence is at least 0.5. Teacher weights are frozen. Teacher class order, image sizes and dataset hashes must match the student. The configured teacher path is `.cache/detection_runs/cubit-det-teacher/checkpoints/best.pt`.

Compare the student baseline and distilled student using the same seed, splits, resolution, training budget and evaluation protocol. The binary segmentation checkpoint uses a different output task; train the detection teacher before the distilled detection student.

## Resume and evaluate

```powershell
$run = ".cache/detection_runs/cubit-det-student-kd"
& $sdd detect train --config "$run/resolved.yaml" --machine $machine --resume "$run/checkpoints/last.pt"

& $sdd detect evaluate --config "$run/resolved.yaml" --machine $machine --checkpoint "$run/checkpoints/best.pt" --split test --output "$run/test"

& $sdd detect predict --config "$run/resolved.yaml" --machine $machine --checkpoint "$run/checkpoints/best.pt" --input path/to/images --output "$run/predictions"
```

Resume checks config, teacher checkpoint, prepared data, micro-batch and precision identities. Checkpoints include optimizer, scheduler, scaler and RNG state. Evaluate selects an explicit split and outputs COCO mAP50:95, mAP50, mAP75, size-specific AP, recall, per-class AP and original-coordinate predictions. Use validation to choose checkpoints and test for final reporting.

## Verification status

CPU integration checks cover prepare, image leakage rejection, train, checkpoint resume, COCO evaluation, prediction and detection distillation backward. The code also loads the official COCO weights for both backbones and verifies checkpoint architecture compatibility. The software tests use isolated crops from CUBIT-InSeg training images with test box annotations; their AP values measure software behavior. Full CUBIT-Det and CUDA training verification require the missing image archives and an available GPU.
