# Handoff triển khai và vận hành YOLO26–CUPID trên CUBIT-Det

## Trạng thái bàn giao ngày 04/12/2026

| Mục | Trạng thái đã kiểm tra |
|---|---|
| Checkout | `extend/detection`, HEAD `8e92ab2` và working tree có code YOLO26 mới. Đã hoàn tất bước 1–5. Bước 6 trong [plan](cubit-yolo26-crosskd-plan.md) đang chạy nền. |
| Dữ liệu | `data/CUBIT-Det/prepared/yolo11/data.yaml` dùng được cho YOLO26. Audit báo `ready=true`. Số ảnh và số file nhãn lần lượt khớp 3.980 train, 442 val, 1.105 test. ID 0 crack, 1 spalling, 2 moisture. Manifest SHA-256 `73be2820d38266a5fc45a0a58a4af1e6354a8ca7e6e7340dd7007722b57b7aaf`. |
| Baseline | `artifacts/detection/cubit-det-yolo11n-960-bf16` đã xong 150 epoch. Ở input 960, val mAP50–95 đạt 51,17%, test đạt 47,2%. Dùng làm mốc tham khảo. So sánh trực tiếp cần cùng split, shape và quy trình đo. [Báo cáo baseline](artifacts/detection/cubit-det-yolo11n-960-bf16/benchmark/review.md) |
| Môi trường local | Python 3.14.2, torch 2.11.0+cu130, torchvision 0.26.0+cu130, Ultralytics 8.4.225 trong `.venv`. GPU RTX 3070 Ti 8 GiB. Sáu test trong `tests/test_detection.py` đã pass. |
| Pretrained | Có `.cache/detection_weights/yolo26l.pt`, SHA-256 `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26`. [Ultralytics assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |
| Probe FP32 | RTX 3070 Ti, micro-batch 1, 1088×1920. Teacher dùng khoảng 6,97 GiB peak allocation ở dry-run và 7,24 GiB qua 9 ảnh, hai bước optimizer với effective batch 8. Student tính cả hai loss KD và backward ở 1,92 GiB peak allocation trong probe tập con. [Probe Teacher](artifacts/detection/cubit-y26l-fullhd-probe-20261204-034145/result.json) · [Smoke Teacher](.cache/yolo26-gpu-accum-034548/runs/teacher/history.json) · [Probe Student](.cache/yolo26-fullhd-smoke-20261204-034315/runs/student-probe/result.json) |
| Run Teacher | `cubit-y26l-teacher` chạy nền với AMP BF16, micro-batch 1, effective batch 8 và 2 workers. Tối đa 100 epoch và patience 50 theo validation mAP50–95. [Trạng thái](artifacts/detection/cubit-y26l-teacher/state.json) · [Log](artifacts/detection/cubit-y26l-teacher/train.log) · [YAML](artifacts/detection/cubit-y26l-teacher/resolved.yaml) |
| Công việc đang chờ | Chọn Teacher best sau khi run kết thúc, train Student trên toàn bộ dataset, đánh giá test và đo trên thiết bị edge đích. |

## Điểm nối vào repo

- `sdd detect` đọc `backend: yolo26` cho `validate/train/evaluate/predict`. Hai cấu hình ở `configs/detection/yolo26/`. Cài dependency qua extra `yolo26`. `predict` và `evaluate` nạp Student độc lập và chỉ chạy nhánh one-to-one.
- Backend YOLO dùng YOLO labels 0-based, native YOLO26 loss và metadata letterbox để đổi box về tọa độ ảnh gốc. Run dùng chung device lock với detection cũ, lưu `last.pt` để resume và `best.pt` để inference hoặc distill. Hỗ trợ `predict --benchmark` để ghi latency batch 1.
- `scripts/prepare_cubit_det_yolo.py` hiện là file untracked trong checkout này. Máy khác cần mang theo script hoặc bộ dữ liệu đã audit, rồi cập nhật `path` tuyệt đối trong `data.yaml` cho máy đó. Kiểm tra manifest trước khi tái dùng checkpoint. [Audit](artifacts/data/cubit-det-yolo11/data_audit.json) · [Manifest](artifacts/data/cubit-det-yolo11/manifest.csv)
- GitNexus upstream trên nhánh cho `detection.cli.execute`, `detection.config.load_config` và `detection.engine.train` trả `LOW`. Caller trực tiếp lần lượt là `cli.execute`, `detection.cli.execute`, `detection.cli.execute`. Các luồng bị ảnh hưởng đi qua `main` và `execute`; số caller của `train` là cận dưới. Trước khi sửa từng symbol, chạy lại impact trên checkout đích theo [AGENTS.md](AGENTS.md). Kiểm tra `UNKNOWN` bằng tìm kiếm, báo `HIGH/CRITICAL` trước sửa và chạy `detect_changes(scope="all")` trước commit.

## Hợp đồng model và loss

| Phần | Thiết kế cần hiện thực |
|---|---|
| Teacher | YOLO26l pretrained, SPPF ở P5. DSEM trên đường P4 đưa vào neck, GFIM trên đường đặc trưng sâu P5, DFEM đảm nhiệm một lần upsample P4 → P3 trước fusion. Ánh xạ các block pretrained theo vai trò sau khi chèn module. Lưu Teacher best còn đủ hai head và trọng số FP32 để distill. [DSA-YOLO, DSEM và GFIM](https://doi.org/10.1080/10095020.2026.2709944) · [YOLO-Crack, DFEM §2.3](https://www.mdpi.com/1424-8220/26/12/3892) |
| Student | Backbone CUPID với CUPID_Block, CUPID_Conv, CrissCross Attention và depthwise downsampling. P5 dùng Lite-ASPP thay SPPF, bottleneck 1×1 xuống C/4, ba nhánh DW 3×3 dilation 1/2/3 + PW 1×1, concat và chiếu 1×1. Nối các mức P3/P4/P5 vào neck và head YOLO26n. Phiên bản đầu dùng nhánh chính CUPID. [Mã CUPID của tác giả](https://github.com/BenyunZhao/CUPID-defect-detector) |
| Feature KD | Lấy ba tensor **sau neck, trước Detect**. Mỗi mức có adapter 1×1 từ số kênh Student sang Teacher, L2-normalize theo chiều kênh, rồi MSE. Hai model nhận cùng tensor ảnh đã augmentation. Với H×W = 1088×1920, ba lưới lần lượt là 136×240, 68×120, 34×60. [LDD-YOLOv11, §3.3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13766049/) |
| CrossKD | Trên **one-to-many**, lấy tensor trung gian trong hai tower box/cls (`cv2`/`cv3`) tại mỗi mức. Điểm nối khởi đầu đề xuất là sau block đầu và trước block kế tiếp. Kiểm tra shape trên version đã khóa. Chiếu kênh rồi chạy phần còn lại của **cùng tower Teacher**. Target là output dense của Teacher ở cùng điểm lưới, trước top-k/NMS. Teacher `eval().requires_grad_(False)`; chỉ forward sinh target nằm trong `no_grad`. Đường cross-head phải giữ autograd về Student. [CrossKD, Fig. 1(c)](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_CrossKD_Cross-Head_Knowledge_Distillation_for_Object_Detection_CVPR_2024_paper.html) |
| Objective | `Ldet_native + λf(t)·Lfeat + λc(t)·(BCEWithLogits(z_cross, sigmoid(z_teacher)) + β·Lbox)`. YOLO26 có `reg_max=1`. Tính `1−GIoU` trên cặp box đã decode cùng hệ tọa độ ở các vị trí foreground do native assigner chọn. Mask rỗng cho box loss bằng 0 hữu hạn. Giữ native loss cho cả one-to-one và one-to-many. |

**Mặc định.** Input camera 1920×1080 được letterbox thành tensor **H×W = 1088×1920** khi train, evaluate và predict. Teacher fine-tune với AMP BF16 cho forward, còn native loss và checkpoint dùng FP32. Student và distillation dùng FP32. Hai cấu hình dùng micro-batch 1 và horizontal flip cho train. Lịch Student giữ ground truth ở mọi epoch, ramp Feature KD rồi thêm CrossKD.

**Điều chỉnh kiến trúc.** DSEM, GFIM và DFEM được chuyển sang các điểm nối của YOLO26l. GFIM dùng hai khối Swin liên tiếp với cửa sổ thường và cửa sổ dịch ở P5. Các module Teacher đều có nhánh residual với gain khởi tạo 0,1 để giữ ảnh hưởng của trọng số pretrained ở đầu fine-tune.

## Chạy và theo dõi

**Có thể chạy ngay** từ root bằng PowerShell để đối chiếu checkout, manifest và regression suite.

```powershell
git status --short --branch
Get-FileHash artifacts/data/cubit-det-yolo11/manifest.csv
Get-Content data/CUBIT-Det/prepared/yolo11/data.yaml
.\.venv\Scripts\python.exe -m pytest -q tests/test_detection.py
nvidia-smi
```

**Lệnh chạy chính.** Hai YAML dùng output root `artifacts/detection`; Student tham chiếu `cubit-y26l-teacher/checkpoints/best.pt`. Profile local dùng `cuda:0` và micro-batch 1. YAML đặt tối đa 100 epoch Teacher với patience 50, 120 epoch Student, Feature KD từ epoch 6 và CrossKD từ epoch 11 khi đếm từ 1. Với Teacher đang chạy, theo dõi tiến trình bằng `state.json` và `train.log`.

```powershell
$sdd = '.\.venv\Scripts\sdd.exe'
$env:YOLO_CONFIG_DIR = (Join-Path (Get-Location) '.cache/ultralytics')
$teacher = 'configs/detection/yolo26/teacher.yaml'
$student = 'configs/detection/yolo26/student_kd.yaml'
$teacherRun = 'artifacts/detection/cubit-y26l-teacher'
$studentRun = 'artifacts/detection/cubit-cupid-crosskd'

& $sdd detect train --config $teacher --run-id cubit-y26l-probe --dry-run
if ($LASTEXITCODE -ne 0) { throw 'Xem lỗi probe Teacher.' }
& $sdd detect train --config $teacher --run-id cubit-y26l-teacher
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra trạng thái và checkpoint Teacher.' }
& $sdd detect evaluate --config "$teacherRun/resolved.yaml" --checkpoint "$teacherRun/checkpoints/best.pt" --split validation --output "$teacherRun/validation"
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra validation của Teacher.' }
```

Đọc AP/recall của ba lớp và FP trên validation, ghi hash Teacher best vào metadata Student. Probe KD phải thực sự kích hoạt cả hai loss và chạy backward ở kích thước đích dù epoch đầu của run chính là warm-up. Kiểm tra số bước optimizer của dry-run bằng 0.

```powershell
& $sdd detect train --config $student --run-id cubit-cupid-kd-probe --dry-run
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra gradient, shape và VRAM của KD probe.' }
& $sdd detect train --config $student --run-id cubit-cupid-crosskd
if ($LASTEXITCODE -ne 0) { throw 'Xem log Student và checkpoint cuối.' }
& $sdd detect evaluate --config "$studentRun/resolved.yaml" --checkpoint "$studentRun/checkpoints/best.pt" --split test --output "$studentRun/test"
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra đánh giá test của Student.' }
$edgeImage = (Get-ChildItem 'data/CUBIT-Det/prepared/yolo11/images/test' -File | Select-Object -First 1).FullName
& $sdd detect predict --config "$studentRun/resolved.yaml" --checkpoint "$studentRun/checkpoints/best.pt" --input $edgeImage --output "$studentRun/edge-benchmark" --benchmark --set runtime.device=cpu
```

**Trong lúc train**, mở PowerShell thứ hai tại root và chọn run đang theo dõi. Trainer ghi sự kiện có timestamp vào `train.log`, lưu PID, epoch/step và pha KD vào `state.json`, ghi λ, loss riêng, val mAP, thời gian/epoch và peak VRAM vào `history.json`. Cập nhật checkpoint nguyên tử sau epoch. Nếu log đứng, đối chiếu PID/GPU và thời gian sửa checkpoint trước khi khởi động lại.

Sau mỗi epoch, `validation_metrics.json` ghi chỉ số mới nhất, `best_validation_metrics.json` khớp `best.pt`. Thư mục `plots/` có `training.png`, `validation.png` và `runtime.png`.

```powershell
$run = 'artifacts/detection/cubit-cupid-crosskd'
Get-Content "$run/state.json"
Get-Content "$run/history.json" -Tail 35
Get-ChildItem "$run/checkpoints" | Select-Object Name,Length,LastWriteTime
nvidia-smi
Get-Content "$run/train.log" -Tail 20 -Wait
```

Nhấn Ctrl+C ở cửa sổ theo dõi để thoát lệnh đọc log. Khi loss thành NaN/Inf, giữ checkpoint hữu hạn cuối cùng, ghi batch/pha gây lỗi và tái hiện bằng probe trước khi resume. Khi train hoàn tất, kiểm tra exit code, epoch cuối, khả năng nạp best và đường dẫn metrics.

**Khi gián đoạn**, dùng cùng run ID, config, manifest và Teacher hash. Checkpoint last phải mang epoch/step, Student, adapter, optimizer, scheduler, RNG và trạng thái AMP nếu dùng. Ví dụ resume trong shell đã khai báo `$sdd` và `$run` (đổi `$run` sang đường dẫn Teacher nếu cần).

```powershell
& $sdd detect train --config "$run/resolved.yaml" --resume "$run/checkpoints/last.pt"
```

**Khi OOM ở probe**, ghi shape thực và lỗi từ `train.log`. Nếu cần giữ Full HD, có thể thử GPU nhiều VRAM hơn. Nếu cần giảm input, có thể thử H×W = 1088×1440 cho ảnh gần 4:3 với run ID riêng. Cấu hình Teacher và Student phải cùng kích thước.

**Nghiệm thu.** Chọn checkpoint bằng validation. Đánh giá Student độc lập với Teacher và adapter trên test, ghi mAP50–95, AP/recall từng lớp, FP/ảnh tại ngưỡng confidence và IoU cố định. Đo latency end-to-end batch 1, p50/p95 và peak memory trên thiết bị đích sau warm-up, ghi runtime, input và precision. Nếu chỉ có phép đo Docker trên host, ghi rõ phần cứng host và để phép đo edge thực ở trạng thái chờ. Cập nhật [plan](cubit-yolo26-crosskd-plan.md) và dòng trạng thái bằng đường dẫn kết quả.
